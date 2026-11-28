"""
smc_mixture.py
==============
Inversione dei segni generati da lmf_mixture_burst / lmf_mixture_herd con un filtro a particelle.

Modello (a livello di soli segni i due generatori hanno la STESSA verosimiglianza):
  stampa per stampa, lo stato "wrapper" w dice se la stampa precedente puo' essere seguita da una copia
    w = 0  : la stampa precedente era rumore (o inizio blocco)  -> si estrae un nuovo evento
    w = 1  : la stampa precedente era la prima stampa di un evento non di rumore:
             con prob. pc = p_burst (o p_herd) la stampa corrente e' una COPIA (stesso segno)
    w = 2  : la stampa precedente era una copia: nuova copia con prob. 1 - p_geom
  nuovo evento: rumore (p_rand, segno 1/2) | trader veloce (q) | popolazione lenta (resto)
    veloce: n_fast trader a pool fisso, lunghezza Pareto(alpha_f), si rinnovano (segno casuale) a fine metaordine
    lenta : lambda-model, arrivo con prob. lam_s (1 se il pool e' vuoto), lunghezza Pareto(alpha_s)
  Burst: le copie hanno lo stesso id del metaordine (e NON consumano lunghezza); Herd: le copie sono ordini
  autonomi senza metaordine (id = -1). Per i segni e' lo stesso modello; cambia solo l'etichetta
  (copy_mode='burst' | 'herd').

Stato di ogni particella: pool lento {(segno, k, id)}, trader veloci {(segno, k, id)}, w, id dell'ultima stampa.
Proposta localmente ottimale: si marginalizza il tipo di evento (copia / rumore / veloce / lento con o senza arrivo)
e il peso e' la probabilita' predittiva del segno osservato; poi il tipo si campiona dalla posteriore.
Resampling sistematico adattivo; partizione campionata risalendo la genealogia.
Memoria del blocco: T*N*(4+1+2) byte.
"""
import numpy as np
from collections import Counter
from numba import njit
from scipy.special import zeta
from scipy.optimize import minimize

PARAM_NAMES = ('q', 'p_rand', 'lam_s', 'alpha_f', 'alpha_s', 'pc', 'p_geom')


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _hazard(k, alpha):
    return 1.0 - (k / (k + 1.0)) ** alpha


@njit(cache=True)
def _pf(obs, q, p_rand, lam, alpha_f, alpha_s, pc, p_geom, nf, N, M, ess_thr, age_f, age_s, rho, store):
    """Ritorna (loglik, path_id, path_origin, frazione pool pieno).
    origin: 0 rumore, 1 veloce, 2 lenta, 3 copia. id locali: lento = t, veloce rinnovato = T+t,
    pool lento iniziale = 2T+j, veloci iniziali = 2T+M+i; -1 = rumore."""
    T = len(obs)
    psg = np.empty((N, M), np.int8); pk = np.empty((N, M), np.int32); pid = np.empty((N, M), np.int32)
    psg2 = np.empty((N, M), np.int8); pk2 = np.empty((N, M), np.int32); pid2 = np.empty((N, M), np.int32)
    pn = np.zeros(N, np.int32); pn2 = np.zeros(N, np.int32)
    fsg = np.empty((N, nf), np.int8); fk = np.empty((N, nf), np.int32); fid = np.empty((N, nf), np.int32)
    fsg2 = np.empty((N, nf), np.int8); fk2 = np.empty((N, nf), np.int32); fid2 = np.empty((N, nf), np.int32)
    wst = np.zeros(N, np.int8); wst2 = np.zeros(N, np.int8)
    wid = np.full(N, -1, np.int32); wid2 = np.full(N, -1, np.int32)

    for i in range(N):
        n0 = 0
        while n0 < M - 1 and np.random.random() < rho:
            n0 += 1
        pn[i] = n0
        for j in range(n0):
            psg[i, j] = 1 if np.random.random() < 0.5 else -1
            pk[i, j] = np.searchsorted(age_s, np.random.random())
            pid[i, j] = 2 * T + j
        for j in range(nf):
            fsg[i, j] = 1 if np.random.random() < 0.5 else -1
            fk[i, j] = np.searchsorted(age_f, np.random.random())
            fid[i, j] = 2 * T + M + j

    if store:
        E = np.empty((T, N), np.int32)
        O = np.empty((T, N), np.uint8)
        A = np.empty((T, N), np.uint16)
    else:
        E = np.empty((1, 1), np.int32)
        O = np.empty((1, 1), np.uint8)
        A = np.empty((1, 1), np.uint16)

    w = np.full(N, 1.0 / N)
    anc = np.arange(N)
    ll = 0.0
    n_full = 0
    p_cont = 1.0 - p_geom
    ps = 1.0 - p_rand - q

    for t in range(T):
        s = obs[t]
        sp = obs[t - 1] if t > 0 else 0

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
                wst2[i] = wst[a]
                wid2[i] = wid[a]
                for m in range(pn[a]):
                    psg2[i, m] = psg[a, m]
                    pk2[i, m] = pk[a, m]
                    pid2[i, m] = pid[a, m]
                for m in range(nf):
                    fsg2[i, m] = fsg[a, m]
                    fk2[i, m] = fk[a, m]
                    fid2[i, m] = fid[a, m]
            psg, psg2 = psg2, psg
            pk, pk2 = pk2, pk
            pid, pid2 = pid2, pid
            pn, pn2 = pn2, pn
            fsg, fsg2 = fsg2, fsg
            fk, fk2 = fk2, fk
            fid, fid2 = fid2, fid
            wst, wst2 = wst2, wst
            wid, wid2 = wid2, wid
            for i in range(N):
                w[i] = 1.0 / N
        else:
            for i in range(N):
                anc[i] = i
        if store:
            for i in range(N):
                A[t, i] = anc[i]

        tot = 0.0
        for i in range(N):
            n = pn[i]
            if n >= M:
                n_full += 1
            pcopy = 0.0
            if wst[i] == 1:
                pcopy = pc
            elif wst[i] == 2:
                pcopy = p_cont
            rest = 1.0 - pcopy
            c_c = pcopy if (wst[i] > 0 and s == sp) else 0.0
            c_n = rest * p_rand * 0.5
            nfs = 0
            for m in range(nf):
                if fsg[i, m] == s:
                    nfs += 1
            c_f = rest * q * nfs / nf
            ns = 0
            for m in range(n):
                if psg[i, m] == s:
                    ns += 1
            qa = 1.0 if n == 0 else (lam if n < M else 0.0)
            wn = 0.0
            if qa < 1.0:
                wn = (1.0 - qa) * ns / n
            hp = 0.5 * qa
            lp = (ns + (1 if s == 1 else 0)) / (n + 1.0)
            lm = (ns + (1 if s == -1 else 0)) / (n + 1.0)
            c_s0 = rest * ps * wn
            c_sp = rest * ps * hp * lp
            c_sm = rest * ps * hp * lm
            W = c_c + c_n + c_f + c_s0 + c_sp + c_sm
            w[i] *= W
            tot += w[i]
            if W <= 0.0:
                if store:
                    E[t, i] = -1
                    O[t, i] = 0
                continue

            u = np.random.random() * W
            emitted = -1
            origin = 0
            if u < c_c:                                           # copia
                emitted = wid[i]
                origin = 3
                wst[i] = 2
            elif u < c_c + c_n:                                   # rumore
                wst[i] = 0
                wid[i] = -1
            elif u < c_c + c_n + c_f:                             # trader veloce
                r = int(np.random.random() * nfs)
                if r >= nfs:
                    r = nfs - 1
                jj = -1
                c = 0
                for m in range(nf):
                    if fsg[i, m] == s:
                        if c == r:
                            jj = m
                            break
                        c += 1
                emitted = fid[i, jj]
                origin = 1
                kk = fk[i, jj] + 1
                if np.random.random() < _hazard(kk, alpha_f):
                    fsg[i, jj] = 1 if np.random.random() < 0.5 else -1
                    fk[i, jj] = 0
                    fid[i, jj] = T + t
                else:
                    fk[i, jj] = kk
                wst[i] = 1
                wid[i] = emitted
            else:                                                 # popolazione lenta
                a = 0
                if u >= c_c + c_n + c_f + c_s0:
                    if u < c_c + c_n + c_f + c_s0 + c_sp:
                        a = 1
                    else:
                        a = -1
                nsa = ns
                if a != 0:
                    psg[i, n] = a
                    pk[i, n] = 0
                    pid[i, n] = t
                    n += 1
                    if a == s:
                        nsa += 1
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
                origin = 2
                kk = pk[i, mm] + 1
                if np.random.random() < _hazard(kk, alpha_s):
                    n -= 1
                    psg[i, mm] = psg[i, n]
                    pk[i, mm] = pk[i, n]
                    pid[i, mm] = pid[i, n]
                else:
                    pk[i, mm] = kk
                pn[i] = n
                wst[i] = 1
                wid[i] = emitted
            if store:
                E[t, i] = emitted
                O[t, i] = origin

        if tot > 0.0:
            ll += np.log(tot)
            for i in range(N):
                w[i] /= tot
        else:
            ll += -700.0
            for i in range(N):
                w[i] = 1.0 / N

    path = np.full(T, -1, np.int32)
    porg = np.zeros(T, np.uint8)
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
            porg[t] = O[t, cur]
            cur = A[t, cur]
    return ll, path, porg, n_full / max(T * N, 1)


def _age_cdf(alpha, kmax=20000):
    p = (np.arange(kmax + 1) + 1.0) ** (-alpha)
    return np.cumsum(p) / p.sum()


def _rho(lam, alpha):
    return float(min(lam * float(zeta(max(alpha, 1.05))), 0.97))


def default_params(**kw):
    p = dict(q=0.65, p_rand=0.1, lam_s=0.3, alpha_f=3.0, alpha_s=1.5, pc=0.3, p_geom=0.6, n_fast=1)
    p.update({('pc' if k in ('p_burst', 'p_herd') else k): v for k, v in kw.items()})
    return p


def pf_block(signs, params, n_particles=256, max_pool=64, ess_frac=0.5, store=True):
    """Filtro su un blocco contiguo. Ritorna (loglik, path_id locale, origine, frazione pool pieno)."""
    if n_particles > 65535:
        raise ValueError("n_particles deve essere <= 65535")
    p = default_params(**params)
    obs = np.where(np.asarray(signs) > 0, 1, -1).astype(np.int8)
    return _pf(obs, float(p['q']), float(p['p_rand']), float(p['lam_s']), float(p['alpha_f']), float(p['alpha_s']),
               float(p['pc']), float(p['p_geom']), int(p['n_fast']), int(n_particles), int(max_pool),
               float(ess_frac), _age_cdf(p['alpha_f']), _age_cdf(p['alpha_s']),
               _rho(p['lam_s'], p['alpha_s']), bool(store))


def assign_pf_mixture(signs, day_codes, params, copy_mode='burst', n_particles=256, n_grid_particles=64,
                      block_size=40000, max_pool=64, ess_frac=0.5, seed=None, verbose=True):
    """Partizione campionata dal filtro. params = dict (o lista di dict: scelta per verosimiglianza per blocco).
    copy_mode='burst': le copie ereditano il metaordine; 'herd': le copie sono singoli (flag noise).
    Ritorna (trader zeros, meta_id, noise_flag, cls, origin) con cls 0 = lenta, 1 = veloce, origin 0..3."""
    grid = list(params) if isinstance(params, (list, tuple)) else [params]
    if copy_mode not in ('burst', 'herd'):
        raise ValueError("copy_mode deve essere 'burst' o 'herd'")
    if seed is not None:
        _seed(int(seed))
    signs = np.asarray(signs)
    day_codes = np.asarray(day_codes)
    n = len(signs)
    trader_out = np.zeros(n, dtype=np.int64)
    meta_out = np.empty(n, dtype=np.int64)
    noise_out = np.zeros(n, dtype=bool)
    cls_out = np.zeros(n, dtype=np.int8)
    org_out = np.zeros(n, dtype=np.int8)
    if n == 0:
        return trader_out, meta_out, noise_out, cls_out, org_out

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
                lls = [pf_block(sg, g, n_grid_particles, max_pool, ess_frac, store=False)[0] for g in grid]
                best = int(np.argmax(lls))
            else:
                best = 0
            chosen[best] += T
            p = default_params(**grid[best])
            nf = int(p['n_fast'])
            ll, path, org, f_full = pf_block(sg, grid[best], n_particles, max_pool, ess_frac, store=True)
            full.append(f_full)
            org = org.astype(np.int8)
            ids = path.astype(np.int64)
            # classe: veloce se l'id e' di un trader veloce (T <= id < 2T oppure id >= 2T+M); le copie la ereditano
            fast = ((ids >= T) & (ids < 2 * T)) | (ids >= 2 * T + max_pool)
            cls = fast.astype(np.int8)
            single = (org == 0) | ((org == 3) & (copy_mode == 'herd'))
            ids = ids + base
            ids[single] = base + 2 * T + max_pool + nf + np.cumsum(single)[single]       # id unici per i singoli
            meta_out[lo:hi], noise_out[lo:hi], cls_out[lo:hi], org_out[lo:hi] = ids, single, cls, org
            base += 3 * T + max_pool + nf + 1
    if verbose:
        tot = sum(chosen.values())
        summ = ', '.join(f"#{k}: {100 * c / tot:.0f}%" for k, c in sorted(chosen.items()))
        share = [100 * np.mean(org_out == k) for k in range(4)]
        print(f"[pf_mixture] copy_mode={copy_mode}; griglia scelta (quota di trade): {summ}; "
              f"origine inferita: rumore {share[0]:.1f}%, veloce {share[1]:.1f}%, lenta {share[2]:.1f}%, copie {share[3]:.1f}%; "
              f"pool pieno nel {100 * np.mean(full):.3f}% delle particelle-passo (se > 1% aumentare max_pool)")
    return trader_out, meta_out, noise_out, cls_out, org_out


# ----------------------------------------------------------------------------
# Stima per massima verosimiglianza (filtro a particelle, semi fissati => funzione deterministica)
# ----------------------------------------------------------------------------
def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return np.log(p / (1 - p))


def _to_params(x, free, base):
    p = dict(base)
    for v, nm in zip(x, free):
        if nm in ('alpha_f', 'alpha_s'):
            p[nm] = float(np.exp(v))
        elif nm == 'lam_s':
            p[nm] = float(np.clip(_sig(v), 0.01, 0.99))
        elif nm == 'p_geom':
            p[nm] = float(np.clip(_sig(v), 0.02, 0.99))
        else:
            p[nm] = float(_sig(v))
    p['p_rand'] = float(min(p['p_rand'], 0.98))
    p['q'] = float(min(p['q'], 1.0 - p['p_rand'] - 1e-3))
    return p


def _from_params(p, free):
    out = []
    for nm in free:
        out.append(np.log(p[nm]) if nm in ('alpha_f', 'alpha_s') else _logit(p[nm]))
    return np.array(out)


def fit_params(signs, init=None, free=('q', 'p_rand', 'lam_s', 'alpha_f', 'pc', 'p_geom'), fit_len=30000,
               n_windows=3, n_particles=96, max_pool=64, maxiter=400, step=0.6, seed=11, verbose=True):
    """Massima verosimiglianza con Nelder-Mead su una finestra di dati (n_windows tratti di fit_len/n_windows trade,
    equispaziati). Ritorna (dict dei parametri, log-verosimiglianza per trade).
    I parametri non in `free` restano ai valori di `init` (es. alpha_s fissato)."""
    signs = np.asarray(signs)
    base = default_params(**(init or {}))
    free = tuple(free)
    L = max(int(fit_len // n_windows), 1000)
    starts = np.unique(np.linspace(0, max(len(signs) - L, 0), n_windows).astype(int))
    wins = [signs[a:a + L] for a in starts]
    ntot = sum(len(w) for w in wins)
    state = dict(best=np.inf, calls=0)

    def f(x):
        p = _to_params(x, free, base)
        _seed(seed)
        ll = sum(pf_block(w, p, n_particles, max_pool, store=False)[0] for w in wins)
        state['calls'] += 1
        if ll != ll:
            return 1e12
        if -ll < state['best']:
            state['best'] = -ll
        return -ll

    x0 = _from_params(base, free)
    simplex = np.vstack([x0] + [x0 + step * np.eye(len(x0))[i] for i in range(len(x0))])   # passo 0.6 nello spazio trasformato
    res = minimize(f, x0, method='Nelder-Mead', options=dict(maxiter=maxiter, xatol=3e-2, fatol=0.3, initial_simplex=simplex))
    p = _to_params(res.x, free, base)
    if verbose:
        print(f"[pf_mixture fit] {state['calls']} valutazioni, ll/trade = {-res.fun / ntot:.4f}; "
              + ', '.join(f"{k}={p[k]:.3g}" for k in PARAM_NAMES))
    return p, -res.fun / ntot