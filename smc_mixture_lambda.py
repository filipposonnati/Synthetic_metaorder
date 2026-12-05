"""
smc_mixture_lambda.py
=====================
Inversione dei segni generati da lmf_mixture_burst_lambda con un filtro a particelle.
E' la versione di smc_mixture.py per il nuovo modello, in cui ENTRAMBE le popolazioni
(lenta e veloce) sono lambda-model a pool variabile.

Modello (a livello di soli segni):
  stampa per stampa, lo stato "wrapper" w dice se la stampa precedente puo' essere seguita da una copia
    w = 0  : la stampa precedente era rumore (o inizio blocco)  -> si estrae un nuovo evento
    w = 1  : la stampa precedente era la prima stampa di un evento non di rumore:
             con prob. pc = p_burst (o p_herd) la stampa corrente e' una COPIA (stesso segno)
    w = 2  : la stampa precedente era una copia: nuova copia con prob. 1 - p_geom
  nuovo evento: rumore (p_rand, segno 1/2) | popolazione veloce (q) | popolazione lenta (resto)
    veloce: lambda-model, arrivo con prob. lam_f (1 se il pool e' vuoto), lunghezza Pareto(alpha_f)
    lenta : lambda-model, arrivo con prob. lam_s (1 se il pool e' vuoto), lunghezza Pareto(alpha_s)
  Burst: le copie hanno lo stesso id del metaordine (e NON consumano lunghezza); Herd: le copie sono ordini
  autonomi senza metaordine (id = -1). Per i segni e' lo stesso modello; cambia solo l'etichetta
  (copy_mode='burst' | 'herd').

Stato di ogni particella: pool lento {(segno, k, id)}, pool veloce {(segno, k, id)}, w, id dell'ultima stampa.
Proposta localmente ottimale: si marginalizza il tipo di evento (copia / rumore / veloce / lento, ciascuno con o
senza arrivo) e il peso e' la probabilita' predittiva del segno osservato; poi il tipo si campiona dalla posteriore.
Resampling sistematico adattivo; partizione campionata risalendo la genealogia.
Memoria del blocco: T*N*(4+1+2) byte.

lam_s e lam_f sono limitati a 0.98/zeta(alpha), come nel generatore lmf_mixture_burst_lambda.
"""
import numpy as np
from collections import Counter
from numba import njit
from scipy.special import zeta
from scipy.optimize import minimize

PARAM_NAMES = ('q', 'p_rand', 'lam_s', 'lam_f', 'alpha_f', 'alpha_s', 'pc', 'p_geom')


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _hazard(k, alpha):
    return 1.0 - (k / (k + 1.0)) ** alpha


@njit(cache=True)
def _pool_w(sg, i, n, M, s, lam):
    """Per il pool della particella i: ritorna (ns, w_noarrivo, w_arrivo+, w_arrivo-), cioe' le probabilita'
    che il pool emetta il segno s senza arrivo / con arrivo di un metaordine +1 / -1."""
    ns = 0
    for m in range(n):
        if sg[i, m] == s:
            ns += 1
    qa = 1.0 if n == 0 else (lam if n < M else 0.0)
    w0 = 0.0
    if qa < 1.0:
        w0 = (1.0 - qa) * ns / n
    hp = 0.5 * qa
    lp = (ns + (1 if s == 1 else 0)) / (n + 1.0)
    lm = (ns + (1 if s == -1 else 0)) / (n + 1.0)
    return ns, w0, hp * lp, hp * lm


@njit(cache=True)
def _pool_step(sg, pk, pid, i, n, s, a, ns, alpha, new_id):
    """Arrivo a in {0,+1,-1} (nuovo id = new_id) ed esecuzione di un metaordine di segno s scelto a caso.
    Ritorna (id emesso, nuova dimensione del pool)."""
    nsa = ns
    if a != 0:
        sg[i, n] = a
        pk[i, n] = 0
        pid[i, n] = new_id
        n += 1
        if a == s:
            nsa += 1
    r = int(np.random.random() * nsa)
    if r >= nsa:
        r = nsa - 1
    mm = -1
    c = 0
    for m in range(n):
        if sg[i, m] == s:
            if c == r:
                mm = m
                break
            c += 1
    emitted = pid[i, mm]
    kk = pk[i, mm] + 1
    if np.random.random() < _hazard(kk, alpha):
        n -= 1
        sg[i, mm] = sg[i, n]
        pk[i, mm] = pk[i, n]
        pid[i, mm] = pid[i, n]
    else:
        pk[i, mm] = kk
    return emitted, n


@njit(cache=True)
def _pf(obs, q, p_rand, lam_s, lam_f, alpha_f, alpha_s, pc, p_geom, N, Ms, Mf, ess_thr,
        age_f, age_s, rho_f, rho_s, store):
    """Ritorna (loglik, path_id, path_origin, frazione pool lento pieno, frazione pool veloce pieno).
    origin: 0 rumore, 1 veloce, 2 lenta, 3 copia. id locali: lento = t, veloce = T+t,
    pool lento iniziale = 2T+j, pool veloce iniziale = 2T+Ms+j; -1 = rumore."""
    T = len(obs)
    ssg = np.empty((N, Ms), np.int8); sk = np.empty((N, Ms), np.int32); sid = np.empty((N, Ms), np.int32)
    ssg2 = np.empty((N, Ms), np.int8); sk2 = np.empty((N, Ms), np.int32); sid2 = np.empty((N, Ms), np.int32)
    fsg = np.empty((N, Mf), np.int8); fk = np.empty((N, Mf), np.int32); fid = np.empty((N, Mf), np.int32)
    fsg2 = np.empty((N, Mf), np.int8); fk2 = np.empty((N, Mf), np.int32); fid2 = np.empty((N, Mf), np.int32)
    sn = np.zeros(N, np.int32); sn2 = np.zeros(N, np.int32)
    fn = np.zeros(N, np.int32); fn2 = np.zeros(N, np.int32)
    wst = np.zeros(N, np.int8); wst2 = np.zeros(N, np.int8)
    wid = np.full(N, -1, np.int32); wid2 = np.full(N, -1, np.int32)

    # pool iniziali ~ prior stazionario approssimato: n geometrico, eta' P(k) ~ (k+1)^-alpha
    for i in range(N):
        n0 = 0
        while n0 < Ms - 1 and np.random.random() < rho_s:
            n0 += 1
        sn[i] = n0
        for j in range(n0):
            ssg[i, j] = 1 if np.random.random() < 0.5 else -1
            sk[i, j] = np.searchsorted(age_s, np.random.random())
            sid[i, j] = 2 * T + j
        n0 = 0
        while n0 < Mf - 1 and np.random.random() < rho_f:
            n0 += 1
        fn[i] = n0
        for j in range(n0):
            fsg[i, j] = 1 if np.random.random() < 0.5 else -1
            fk[i, j] = np.searchsorted(age_f, np.random.random())
            fid[i, j] = 2 * T + Ms + j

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
    n_full_s = 0
    n_full_f = 0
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
                sn2[i] = sn[a]
                fn2[i] = fn[a]
                wst2[i] = wst[a]
                wid2[i] = wid[a]
                for m in range(sn[a]):
                    ssg2[i, m] = ssg[a, m]
                    sk2[i, m] = sk[a, m]
                    sid2[i, m] = sid[a, m]
                for m in range(fn[a]):
                    fsg2[i, m] = fsg[a, m]
                    fk2[i, m] = fk[a, m]
                    fid2[i, m] = fid[a, m]
            ssg, ssg2 = ssg2, ssg
            sk, sk2 = sk2, sk
            sid, sid2 = sid2, sid
            fsg, fsg2 = fsg2, fsg
            fk, fk2 = fk2, fk
            fid, fid2 = fid2, fid
            sn, sn2 = sn2, sn
            fn, fn2 = fn2, fn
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
            ns_n = sn[i]
            nf_n = fn[i]
            if ns_n >= Ms:
                n_full_s += 1
            if nf_n >= Mf:
                n_full_f += 1
            pcopy = 0.0
            if wst[i] == 1:
                pcopy = pc
            elif wst[i] == 2:
                pcopy = p_cont
            rest = 1.0 - pcopy
            c_c = pcopy if (wst[i] > 0 and s == sp) else 0.0
            c_n = rest * p_rand * 0.5
            nfs, f0, fp, fm = _pool_w(fsg, i, nf_n, Mf, s, lam_f)
            nss, s0, spl, smi = _pool_w(ssg, i, ns_n, Ms, s, lam_s)
            c_f0 = rest * q * f0
            c_fp = rest * q * fp
            c_fm = rest * q * fm
            c_s0 = rest * ps * s0
            c_sp = rest * ps * spl
            c_sm = rest * ps * smi
            c_fast = c_f0 + c_fp + c_fm
            W = c_c + c_n + c_fast + c_s0 + c_sp + c_sm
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
            else:
                u -= c_c
                if u < c_n:                                       # rumore
                    wst[i] = 0
                    wid[i] = -1
                else:
                    u -= c_n
                    if u < c_fast:                                # popolazione veloce
                        a = 0
                        if u >= c_f0:
                            a = 1 if u < c_f0 + c_fp else -1
                        emitted, nn = _pool_step(fsg, fk, fid, i, nf_n, s, a, nfs, alpha_f, T + t)
                        fn[i] = nn
                        origin = 1
                        wst[i] = 1
                        wid[i] = emitted
                    else:                                         # popolazione lenta
                        u -= c_fast
                        a = 0
                        if u >= c_s0:
                            a = 1 if u < c_s0 + c_sp else -1
                        emitted, nn = _pool_step(ssg, sk, sid, i, ns_n, s, a, nss, alpha_s, t)
                        sn[i] = nn
                        origin = 2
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
    nn_ = max(T * N, 1)
    return ll, path, porg, n_full_s / nn_, n_full_f / nn_


def _age_cdf(alpha, kmax=20000):
    p = (np.arange(kmax + 1) + 1.0) ** (-alpha)
    return np.cumsum(p) / p.sum()


def _rho(lam, alpha):
    return float(min(lam * float(zeta(max(alpha, 1.05))), 0.97))


def _lam_clip(lam, alpha):
    """Stesso limite di stabilita' usato dal generatore: 0.98 / zeta(alpha)."""
    return float(min(lam, 0.98 / float(zeta(max(alpha, 1.05)))))


def default_params(**kw):
    p = dict(q=0.65, p_rand=0.1, lam_s=0.3, lam_f=0.5, alpha_f=3.0, alpha_s=1.5, pc=0.3, p_geom=0.6)
    p.update({('pc' if k in ('p_burst', 'p_herd') else k): v for k, v in kw.items()})
    return p


def pf_block(signs, params, n_particles=256, max_pool=64, max_pool_fast=32, ess_frac=0.5, store=True):
    """Filtro su un blocco contiguo.
    Ritorna (loglik, path_id locale, origine, frazione pool lento pieno, frazione pool veloce pieno)."""
    if n_particles > 65535:
        raise ValueError("n_particles deve essere <= 65535")
    p = default_params(**params)
    lam_s = _lam_clip(float(p['lam_s']), float(p['alpha_s']))
    lam_f = _lam_clip(float(p['lam_f']), float(p['alpha_f']))
    obs = np.where(np.asarray(signs) > 0, 1, -1).astype(np.int8)
    return _pf(obs, float(p['q']), float(p['p_rand']), lam_s, lam_f, float(p['alpha_f']), float(p['alpha_s']),
               float(p['pc']), float(p['p_geom']), int(n_particles), int(max_pool), int(max_pool_fast),
               float(ess_frac), _age_cdf(p['alpha_f']), _age_cdf(p['alpha_s']),
               _rho(lam_f, p['alpha_f']), _rho(lam_s, p['alpha_s']), bool(store))


def assign_pf_mixture_lambda(signs, day_codes, params, copy_mode='burst', n_particles=256, n_grid_particles=64,
                             block_size=40000, max_pool=64, max_pool_fast=32, ess_frac=0.5, seed=None,
                             verbose=True):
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

    Ms, Mf = int(max_pool), int(max_pool_fast)
    d_starts = np.flatnonzero(np.r_[True, day_codes[1:] != day_codes[:-1]])
    d_ends = np.r_[d_starts[1:], n]
    chosen, full_s, full_f, base = Counter(), [], [], 0
    for a, b in zip(d_starts, d_ends):
        edges = list(range(a, b, int(block_size))) if block_size else [a]
        if len(edges) > 1 and b - edges[-1] < int(block_size) // 4:
            edges.pop()
        edges = edges + [b]
        for lo, hi in zip(edges[:-1], edges[1:]):
            sg = signs[lo:hi]
            T = hi - lo
            if len(grid) > 1:
                lls = [pf_block(sg, g, n_grid_particles, Ms, Mf, ess_frac, store=False)[0] for g in grid]
                best = int(np.argmax(lls))
            else:
                best = 0
            chosen[best] += T
            ll, path, org, fs, ff = pf_block(sg, grid[best], n_particles, Ms, Mf, ess_frac, store=True)
            full_s.append(fs)
            full_f.append(ff)
            org = org.astype(np.int8)
            ids = path.astype(np.int64)
            # classe: veloce se l'id e' di un metaordine veloce (T <= id < 2T oppure id >= 2T+Ms); le copie la ereditano
            fast = ((ids >= T) & (ids < 2 * T)) | (ids >= 2 * T + Ms)
            cls = fast.astype(np.int8)
            single = (org == 0) | ((org == 3) & (copy_mode == 'herd'))
            ids = ids + base
            ids[single] = base + 2 * T + Ms + Mf + np.cumsum(single)[single]      # id unici per i singoli
            meta_out[lo:hi], noise_out[lo:hi], cls_out[lo:hi], org_out[lo:hi] = ids, single, cls, org
            base += 3 * T + Ms + Mf + 1
    if verbose:
        tot = sum(chosen.values())
        summ = ', '.join(f"#{k}: {100 * c / tot:.0f}%" for k, c in sorted(chosen.items()))
        share = [100 * np.mean(org_out == k) for k in range(4)]
        print(f"[pf_mixture_lambda] copy_mode={copy_mode}; griglia scelta (quota di trade): {summ}; "
              f"origine inferita: rumore {share[0]:.1f}%, veloce {share[1]:.1f}%, lenta {share[2]:.1f}%, "
              f"copie {share[3]:.1f}%; pool pieno: lento {100 * np.mean(full_s):.3f}%, "
              f"veloce {100 * np.mean(full_f):.3f}% delle particelle-passo (se > 1% aumentare max_pool / max_pool_fast)")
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
        elif nm in ('lam_s', 'lam_f'):
            p[nm] = float(np.clip(_sig(v), 0.01, 0.99))
        elif nm == 'p_geom':
            p[nm] = float(np.clip(_sig(v), 0.02, 0.99))
        else:
            p[nm] = float(_sig(v))
    p['p_rand'] = float(min(p['p_rand'], 0.98))
    p['q'] = float(min(p['q'], 1.0 - p['p_rand'] - 1e-3))
    return p


def _from_params(p, free):
    return np.array([np.log(p[nm]) if nm in ('alpha_f', 'alpha_s') else _logit(p[nm]) for nm in free])


def fit_params(signs, init=None, free=('q', 'p_rand', 'lam_s', 'lam_f', 'alpha_f', 'pc', 'p_geom'), fit_len=30000,
               n_windows=3, n_particles=96, max_pool=64, max_pool_fast=32, maxiter=400, step=0.6, seed=11,
               verbose=True):
    """Massima verosimiglianza con Nelder-Mead su una finestra di dati (n_windows tratti di fit_len/n_windows trade,
    equispaziati). Ritorna (dict dei parametri, log-verosimiglianza per trade).
    I parametri non in `free` restano ai valori di `init` (es. alpha_s fissato)."""
    signs = np.asarray(signs)
    base = default_params(**(init or {}))
    free = tuple(free)
    L = max(int(fit_len // n_windows), 1000)
    starts = np.unique(np.linspace(0, max(len(signs) - L, 0), n_windows).astype(int))
    wins = [signs[a:a + L] for a in starts]
    ntot = sum(len(w_) for w_ in wins)
    state = dict(best=np.inf, calls=0)

    def f(x):
        p = _to_params(x, free, base)
        _seed(seed)
        ll = sum(pf_block(w_, p, n_particles, max_pool, max_pool_fast, store=False)[0] for w_ in wins)
        state['calls'] += 1
        if ll != ll:
            return 1e12
        if -ll < state['best']:
            state['best'] = -ll
        return -ll

    x0 = _from_params(base, free)
    simplex = np.vstack([x0] + [x0 + step * np.eye(len(x0))[i] for i in range(len(x0))])
    res = minimize(f, x0, method='Nelder-Mead',
                   options=dict(maxiter=maxiter, xatol=3e-2, fatol=0.3, initial_simplex=simplex))
    p = _to_params(res.x, free, base)
    if verbose:
        print(f"[pf_mixture_lambda fit] {state['calls']} valutazioni, ll/trade = {-res.fun / ntot:.4f}; "
              + ', '.join(f"{k}={p[k]:.3g}" for k in PARAM_NAMES))
    return p, -res.fun / ntot