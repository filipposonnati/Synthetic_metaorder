"""
smc_lambda.py
=============
Filtro a particelle (SMC) per ricostruire i metaordini del lambda-model di Lillo-Mike-Farmer con
lunghezze Pareto VERE (nessuna approssimazione geometrica), a partire dai soli segni.

Modello generativo (identico a lmf.simulate_lmf_lambda):
  a ogni passo t
    1. arrivo: con prob. lam (con prob. 1 se il pool e' vuoto) entra un metaordine di segno +-1 (1/2),
       lunghezza L = int(Pareto(alpha) + 1), cioe' P(L >= k) = k^-alpha;
    2. esecuzione: con prob. eps trade di rumore (segno casuale, nessun metaordine); altrimenti un
       metaordine del pool scelto uniformemente emette il suo segno; dopo il k-esimo figlio si
       conclude con prob. h(k) = P(L=k | L>=k) = 1 - (k/(k+1))^alpha.

Stato nascosto di ogni particella: il pool {(segno, k = n. di figli gia' eseguiti, id)}.
Con hazard decrescente lo stato non e' piu' riducibile ai conteggi (il filtro esatto non e' fattibile),
ma la particella contiene l'intero pool, quindi nessuna approssimazione del modello.

Proposta localmente ottimale: per ogni particella si marginalizzano analiticamente arrivo e scelta
del metaordine eseguito; il peso e'
      W = sum_a P(a) * [ eps/2 + (1-eps) * n_s(a) / n(a) ],     a in {nessun arrivo, +, -}
cioe' la probabilita' predittiva del segno osservato; poi arrivo e metaordine eseguito si
campionano dalla loro posteriore data l'osservazione. Resampling sistematico quando ESS < ess_frac*N.

Partizione: ogni particella registra a ogni passo l'id del metaordine eseguito (id = passo di arrivo,
univoco perche' c'e' al piu' un arrivo per passo) e l'indice dell'antenato. A fine blocco si campiona
una particella finale con i pesi e si risale l'ascendenza (genealogia): un campione dalla posteriore
(approssimata) della partizione. La log-verosimiglianza stimata permette di scegliere (lam, eps).

Memoria del blocco: T*N*(4+2) byte (E int32 + antenati uint16). Con N=256 e block_size=60000: ~90 MB.
I metaordini non attraversano i confini dei blocchi (il pool riparte dal prior stazionario approssimato).
"""
import numpy as np
from collections import Counter
from numba import njit
from scipy.special import zeta


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _hazard(k, alpha):
    return 1.0 - (k / (k + 1.0)) ** alpha


@njit(cache=True)
def _pf(obs, lam, eps, alpha, N, M, ess_thr, age_cdf, rho, store):
    """Ritorna (loglik, path_id, frazione di particelle-passo con pool pieno).
    path_id[t] = id locale del metaordine che ha emesso il trade t (-1 = rumore); gli id sono
    t (arrivo al passo t) oppure T + j (metaordine gia' presente nel pool iniziale)."""
    T = len(obs)
    psg = np.empty((N, M), np.int8)
    pk = np.empty((N, M), np.int32)
    pid = np.empty((N, M), np.int32)
    psg2 = np.empty((N, M), np.int8)
    pk2 = np.empty((N, M), np.int32)
    pid2 = np.empty((N, M), np.int32)
    pn = np.zeros(N, np.int32)
    pn2 = np.zeros(N, np.int32)

    # pool iniziale ~ prior stazionario approssimato: n geometrico, eta' P(k) ~ (k+1)^-alpha
    for i in range(N):
        n0 = 0
        while n0 < M - 1 and np.random.random() < rho:
            n0 += 1
        pn[i] = n0
        for j in range(n0):
            psg[i, j] = 1 if np.random.random() < 0.5 else -1
            pk[i, j] = np.searchsorted(age_cdf, np.random.random())
            pid[i, j] = T + j

    if store:
        E = np.empty((T, N), np.int32)
        A = np.empty((T, N), np.uint16)
    else:
        E = np.empty((1, 1), np.int32)
        A = np.empty((1, 1), np.uint16)

    w = np.full(N, 1.0 / N)
    anc = np.arange(N)
    ll = 0.0
    n_full = 0

    for t in range(T):
        s = obs[t]

        # --- resampling sistematico ---
        s2 = 0.0
        for i in range(N):
            s2 += w[i] * w[i]
        if t > 0 and 1.0 / s2 < ess_thr * N:
            u0 = np.random.random() / N
            j = 0
            c = w[0]
            for i in range(N):
                u = u0 + i / N
                while u > c and j < N - 1:
                    j += 1
                    c += w[j]
                anc[i] = j
            for i in range(N):
                a = anc[i]
                pn2[i] = pn[a]
                for m in range(pn[a]):
                    psg2[i, m] = psg[a, m]
                    pk2[i, m] = pk[a, m]
                    pid2[i, m] = pid[a, m]
            psg, psg2 = psg2, psg
            pk, pk2 = pk2, pk
            pid, pid2 = pid2, pid
            pn, pn2 = pn2, pn
            for i in range(N):
                w[i] = 1.0 / N
        else:
            for i in range(N):
                anc[i] = i
        if store:
            for i in range(N):
                A[t, i] = anc[i]

        # --- propagazione con proposta localmente ottimale ---
        tot = 0.0
        for i in range(N):
            n = pn[i]
            if n >= M:
                n_full += 1
            q = 1.0 if n == 0 else (lam if n < M else 0.0)
            ns = 0
            for m in range(n):
                if psg[i, m] == s:
                    ns += 1
            ln = 0.0
            wn = 0.0
            if q < 1.0:
                ln = eps * 0.5 + (1.0 - eps) * ns / n
                wn = (1.0 - q) * ln
            hp = 0.5 * q
            lp = eps * 0.5 + (1.0 - eps) * (ns + (1 if s == 1 else 0)) / (n + 1)
            lm = eps * 0.5 + (1.0 - eps) * (ns + (1 if s == -1 else 0)) / (n + 1)
            wp = hp * lp
            wm = hp * lm
            W = wn + wp + wm
            w[i] *= W
            tot += w[i]
            if W <= 0.0:
                if store:
                    E[t, i] = -1
                continue

            # arrivo ~ posteriore
            u = np.random.random() * W
            a = 0
            la = ln
            if u >= wn:
                if u < wn + wp:
                    a = 1
                    la = lp
                else:
                    a = -1
                    la = lm
            nsa = ns
            if a != 0:
                psg[i, n] = a
                pk[i, n] = 0
                pid[i, n] = t
                n += 1
                if a == s:
                    nsa += 1

            # esecuzione ~ posteriore: rumore oppure uno dei nsa metaordini di segno s
            emitted = -1
            if np.random.random() * la >= 0.5 * eps and nsa > 0:
                r = int(np.random.random() * nsa)
                if r >= nsa:
                    r = nsa - 1
                mm = -1
                c = 0
                for m in range(n):
                    if psg[i, m] == s:
                        if c == r:
                            mm = m
                            break
                        c += 1
                emitted = pid[i, mm]
                kk = pk[i, mm] + 1
                if np.random.random() < _hazard(kk, alpha):
                    n -= 1
                    psg[i, mm] = psg[i, n]
                    pk[i, mm] = pk[i, n]
                    pid[i, mm] = pid[i, n]
                else:
                    pk[i, mm] = kk
            pn[i] = n
            if store:
                E[t, i] = emitted

        if tot > 0.0:
            ll += np.log(tot)
            for i in range(N):
                w[i] /= tot
        else:                                         # tutte le particelle incompatibili: penalita' e reset
            ll += -700.0
            for i in range(N):
                w[i] = 1.0 / N

    path = np.full(T, -1, np.int32)
    if store:
        u = np.random.random()
        c = 0.0
        cur = N - 1
        for i in range(N):
            c += w[i]
            if u < c:
                cur = i
                break
        for t in range(T - 1, -1, -1):
            path[t] = E[t, cur]
            cur = A[t, cur]
    return ll, path, n_full / max(T * N, 1)


def _age_cdf(alpha, kmax=20000):
    p = (np.arange(kmax + 1) + 1.0) ** (-alpha)
    return np.cumsum(p) / p.sum()


def _rho(lam, alpha):
    return float(min(lam * float(zeta(alpha)), 0.97))


def pf_block(signs, lam, eps, alpha, n_particles=256, max_pool=64, ess_frac=0.5, store=True):
    """Filtro su un blocco contiguo. Ritorna (loglik, path_id locale, frazione pool pieno)."""
    if n_particles > 65535:
        raise ValueError("n_particles deve essere <= 65535 (antenati uint16)")
    obs = np.where(np.asarray(signs) > 0, 1, -1).astype(np.int8)
    return _pf(obs, float(lam), float(eps), float(alpha), int(n_particles), int(max_pool),
               float(ess_frac), _age_cdf(alpha), _rho(lam, alpha), bool(store))


def assign_pf(signs, day_codes, alpha, lam_list, eps_list, n_particles=256, n_grid_particles=64,
              block_size=60000, max_pool=64, ess_frac=0.5, seed=None, verbose=True):
    """Partizione campionata dal filtro, con (lam, eps) scelti per massima verosimiglianza (griglia)
    per ogni blocco. Stessa interfaccia di methods_s._assign_hmm: ritorna (trader, metaid, noise)."""
    lam_list = list(lam_list) if isinstance(lam_list, (list, tuple, np.ndarray)) else [lam_list]
    eps_list = list(eps_list) if isinstance(eps_list, (list, tuple, np.ndarray)) else [eps_list]
    grid = [(float(l), float(e)) for l in lam_list for e in eps_list]
    if seed is not None:
        _seed(int(seed))

    signs = np.asarray(signs)
    day_codes = np.asarray(day_codes)
    n = len(signs)
    trader_out = np.zeros(n, dtype=np.int64)
    meta_out = np.empty(n, dtype=np.int64)
    noise_out = np.zeros(n, dtype=bool)
    if n == 0:
        return trader_out, meta_out, noise_out

    d_starts = np.flatnonzero(np.r_[True, day_codes[1:] != day_codes[:-1]])
    d_ends = np.r_[d_starts[1:], n]
    chosen, full, base = Counter(), [], 0

    for a, b in zip(d_starts, d_ends):
        edges = list(range(a, b, int(block_size))) if block_size else [a]
        if len(edges) > 1 and b - edges[-1] < int(block_size) // 4:
            edges.pop()
        edges = edges + [b]
        for lo, hi in zip(edges[:-1], edges[1:]):
            sg = signs[lo:hi]
            T = hi - lo
            if len(grid) > 1:
                lls = [pf_block(sg, l, e, alpha, n_grid_particles, max_pool, ess_frac, store=False)[0]
                       for (l, e) in grid]
                best = int(np.argmax(lls))
            else:
                best = 0
            lam, eps = grid[best]
            chosen[grid[best]] += T
            ll, path, f_full = pf_block(sg, lam, eps, alpha, n_particles, max_pool, ess_frac, store=True)
            full.append(f_full)
            noise = path < 0
            ids = path.astype(np.int64) + base
            ids[noise] = base + T + max_pool + np.cumsum(noise)[noise] - 1     # id unici per i trade di rumore
            meta_out[lo:hi], noise_out[lo:hi] = ids, noise
            base += 2 * T + max_pool + 1

    if verbose:
        tot = sum(chosen.values())
        summ = ', '.join(f"lam={p[0]:g} eps={p[1]:g}: {100 * c / tot:.0f}%" for p, c in sorted(chosen.items()))
        print(f"[pf_lambda] parametri scelti (quota di trade): {summ}; pool pieno nel {100 * np.mean(full):.3f}% "
              f"delle particelle-passo (se > 1% aumentare max_pool)")
    return trader_out, meta_out, noise_out