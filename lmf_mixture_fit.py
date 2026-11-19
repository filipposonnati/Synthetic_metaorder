"""
fit_lmf_mixture.py
==================
Calibra i parametri di lmf_mixture sull'ACF dei segni dei dati reali.
  1) calcola l'ACF empirica (giorno per giorno, lag 1..MAX_LAG) dai CSV di DATA_DIR (colonna 3 = segno) usando pooled_acf di acf.py;
  2) ricerca casuale + Nelder-Mead sulla perdita  sum_l w_l [log(C_mod+eps) - log(C_emp+eps)]^2  (lag log-spaziati);
  3) stampa i parametri migliori, li salva in images/fit_lmf_mixture/params.json e disegna ACF empirica vs modello
     (e vs il lambda-model semplice con gli stessi alpha_s, lam_s, p_rand, come riferimento).
Uso: modificare DATA_DIR e lanciare  python fit_lmf_mixture.py
"""
import os, json, time
from os import listdir
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lmf_mixture_burst import simulate_lmf_mixture
from acf import pooled_acf

MODEL = ''                                   # '' = dati reali (database\data); altrimenti database\data_{MODEL}
DATA_DIR = os.path.join('database', 'data' + (f'_{MODEL}' if MODEL else ''))
MAX_FILES = 248
MAX_LAG = 1000
T_SIM = 1_000_000                            # lunghezza delle simulazioni durante la ricerca
N_RANDOM = 150                               # valutazioni della ricerca casuale
N_REFINE = 80                                # valutazioni massime di Nelder-Mead
T_FINAL = 5_000_000                          # simulazione finale per il grafico
FIT_ALPHA_S = False                          # True: stima anche alpha_s (altrimenti fissato a ALPHA_S)
ALPHA_S = 1.5
EPS = 1e-3                                   # pavimento per la perdita (ACF a lag lunghi comparabile al rumore statistico)
OUT_DIR = os.path.join('images', 'acf')
LAGS = np.unique(np.round(np.logspace(0, np.log10(MAX_LAG), 28)).astype(int))
W = 1.0 / (1.0 + 0.5 * np.log10(LAGS))       # peso un po' minore ai lag lunghi (piu' rumorosi)

NAMES = ['q', 'n_fast', 'alpha_f', 'lam_s', 'p_rand', 'p_burst', 'alpha_s']
LO = np.array([0.2, 1, 2.0, 0.15, 0.0, 0.0, 1.3])
HI = np.array([0.9, 4, 5.0, 0.33, 0.3, 0.7, 1.8])


def empirical_acf():
    paths = np.array(sorted(listdir(DATA_DIR)))
    if len(paths) > MAX_FILES:
        paths = paths[np.unique(np.linspace(0, len(paths) - 1, MAX_FILES).round().astype(int))]
    days = []
    for p in paths:
        df = pd.read_csv(os.path.join(DATA_DIR, p), header=None, usecols=[0, 3]).sort_values(0, kind='stable')
        days.append(np.sign(df[3].to_numpy(float)))
    print(f"ACF empirica da {len(days)} giorni, {sum(len(d) for d in days)} trade")
    # Utilizza pooled_acf da acf.py (scarta il lag 0 restituendo da 1 a MAX_LAG)
    return pooled_acf(days, MAX_LAG)[1:]


def model_acf(theta, T, seed):
    q, nf, af, ls, pr, pb, als = theta
    if q + pr >= 0.98:
        return None
    s, _, _ = simulate_lmf_mixture(T, q=q, n_fast=int(round(nf)), alpha_f=af, alpha_s=als, lam_s=min(ls, 0.98 * (als - 1) / als),
                                p_rand=pr, p_burst=pb, p_geom=0.6, seed=seed)
    return pooled_acf([s], MAX_LAG)[1:]


def loss(theta, emp, T=T_SIM, seed=1):
    theta = np.clip(theta, LO, HI)
    if not FIT_ALPHA_S:
        theta = theta.copy(); theta[6] = ALPHA_S
    a = model_acf(theta, T, seed)
    if a is None:
        return 1e9
    # Seleziona solo i lag <= 300 per il fit
    mask = LAGS <= 300
    lags_fit = LAGS[mask]
    w_fit = W[mask]

    # Calcola la perdita solo su questo subset
    d = np.log(np.abs(a[lags_fit - 1]) + EPS) - np.log(np.abs(emp[lags_fit - 1]) + EPS)
    return float(np.sum(w_fit * d * d))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    emp = empirical_acf()
    rng = np.random.default_rng(0)
    t0 = time.time()
    best = (1e18, None)
    print("ricerca casuale ...")
    for i in range(N_RANDOM):
        th = LO + (HI - LO) * rng.random(len(LO))
        th[1] = np.round(th[1])
        l = loss(th, emp)
        if l < best[0]:
            best = (l, th.copy()); print(f"  [{i + 1}/{N_RANDOM}] loss {l:.3f}  " + " ".join(f"{n}={v:.3g}" for n, v in zip(NAMES, th)))
    print("Raffinamento Nelder-Mead ...")
    free = [0, 2, 3, 4, 5] + ([6] if FIT_ALPHA_S else [])
    x0 = best[1].copy()
    def f(z):
        th = x0.copy(); th[free] = z
        return loss(th, emp)
    res = minimize(f, x0[free], method='Nelder-Mead', options=dict(maxfev=N_REFINE, xatol=1e-3, fatol=1e-3))
    th = np.clip(x0, LO, HI); th[free] = np.clip(res.x, LO[free], HI[free])
    if not FIT_ALPHA_S:
        th[6] = ALPHA_S
    print(f"\nloss finale {res.fun:.3f}  ({time.time() - t0:.0f}s)")
    params = dict(q=float(th[0]), n_fast=int(round(th[1])), alpha_f=float(th[2]), alpha_s=float(th[6]),
                  lam_s=float(min(th[3], 0.98 * (th[6] - 1) / th[6])), p_rand=float(th[4]), p_burst=float(th[5]), p_geom=0.6)
    print("parametri:", json.dumps(params))
    with open(os.path.join(OUT_DIR, 'lmf_mixture_params.json'), 'w') as fh:
        json.dump(params, fh, indent=2)

    s, _, _ = simulate_lmf_mixture(T_FINAL, **params, seed=7)
    mod = pooled_acf([s], MAX_LAG)[1:]
    lam_ref = min(params['lam_s'], 0.98 * (params['alpha_s'] - 1) / params['alpha_s'])
    s0, _, _ = simulate_lmf_mixture(T_FINAL, q=0.0, n_fast=1, alpha_f=3.0, alpha_s=params['alpha_s'], lam_s=lam_ref,
                                 p_rand=params['p_rand'], p_burst=params['p_burst'], p_geom=0.6, seed=7)
    ref = pooled_acf([s0], MAX_LAG)[1:]
    lags = np.arange(1, MAX_LAG + 1)
    print("\nlag        ", " ".join(f"{l:7d}" for l in (1, 2, 3, 5, 10, 20, 50, 100, 300, 1000)))
    for nm, a in (('Empirical', emp), ('Mixture', mod), ('Lambda Model', ref)):
        print(f"{nm:11s}", " ".join(f"{a[l - 1]:7.4f}" for l in (1, 2, 3, 5, 10, 20, 50, 100, 300, 1000)))
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.get_cmap('tab10')
    ax.loglog(lags, np.abs(emp), marker = '', linestyle = '-', color = cmap(0), ms=4, lw=1.0, label='Empirical')
    ax.loglog(lags, np.abs(mod), label='LMF mixture', marker = '', linestyle = '-', color = cmap(1), ms=4, lw=1.0)
    ax.loglog(lags, np.abs(ref), label=r'$\lambda$ Model', marker = '', linestyle = '--', color = cmap(4), ms=4, lw=1.0)
    ax.loglog(lags, emp[0] * lags ** -0.5, 'k:', lw=1, label=r'$\tau^{-0.5}$')
    ax.set_xlabel(r'lag $\tau$'); ax.set_ylabel(r'ACF $C(\tau)$'); ax.grid(True, which='both', alpha=0.3); ax.legend()
    ax.set_ylim(1e-3, 1)
    plt.tight_layout(); fig.savefig(os.path.join(OUT_DIR, 'lmf_mixture_fit.png'), dpi=150)
    print("salvato:", os.path.join(OUT_DIR, 'lmf_mixture_fit.png'))


if __name__ == '__main__':
    main()