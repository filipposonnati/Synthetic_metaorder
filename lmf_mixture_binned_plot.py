"""
lmf_mixture_binned_plot.py
==========================
Grafico dell'ACF binnata dei segni: dati empirici vs varie configurazioni di lmf_mixture_burst.
NESSUN fit: i parametri di ogni configurazione sono scritti a mano nell'array CONFIGS.

Il grafico e' lo stesso di lmf_mixture_necessity_binned:
  * pannello alto: ACF empirica raw (punti grigi) e binnata (punti neri), ACF binnata di ogni
    configurazione, curva teorica di coda A * tau^-0.5 (A stimata sulla coda empirica);
  * pannello basso: residui log (ln C_mod - ln C_emp) sui bin.

Output (images/acf/): lmf_mixture_binned_plot.png
Uso: python lmf_mixture_binned_plot.py
"""
import os
from os import listdir
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lmf_mixture_burst import simulate_lmf_mixture
from acf import pooled_acf

# ---------------------------------------------------------------------------
# Configurazione generale
# ---------------------------------------------------------------------------
MODEL = ''                                   # '' = dati reali (database/data); altrimenti database/data_{MODEL}
DATA_DIR = os.path.join('database', 'data' + (f'_{MODEL}' if MODEL else ''))
OUT_DIR = os.path.join('images', 'acf')
OUT_NAME = 'lmf_mixture_binned_plot.png'

MAX_FILES = 248
MAX_LAG = 1000
EPS = 1e-3                                   # pavimento per i residui log
T_SIM = 10_000_000                           # lunghezza di ogni simulazione
N_SEEDS = 3                                  # ACF media su piu' seed
SEED0 = 100

N_BINS = 50                                  # numero di edge dei bin log-spaziati
TAIL_MIN = 100                                # coda: bin con centro >= TAIL_MIN
TAIL_EXP = 0.5                               # esponente teorico della coda (= alpha_s - 1)
SHOW_RAW_EMP = False                          # punti grigi dell'ACF empirica non binnata
SHOW_RESIDUALS = False                        # pannello dei residui

# ---------------------------------------------------------------------------
# Configurazioni da confrontare (modificare liberamente)
# Parametri di simulate_lmf_mixture: q, n_fast, alpha_f, alpha_s, lam_s, p_rand, p_burst, p_geom
# 'color' e 'ls' sono opzionali.
# ---------------------------------------------------------------------------
CONFIGS = [
    dict(label='0.5 params',
         params=dict(q=0.7587, n_fast=3, alpha_f=2.742, alpha_s=1.5, lam_s=0.3111,
                     p_rand=0.01785, p_burst=0.2370, p_geom=0.6),
         color='tab:red', ls='-'),
    dict(label='binned best-fit',
         params=dict(q=0.7271, n_fast=1, alpha_f=3.018, alpha_s=1.5, lam_s=0.2009,
                     p_rand=0.09696, p_burst=0.4063, p_geom=0.6),
         color='tab:blue', ls='-'),
    dict(label='try',
         params=dict(q=0.735, n_fast=3, alpha_f=3.39, alpha_s=1.5, lam_s=0.198,
                     p_rand=0.0835, p_burst=0.4192, p_geom=0.6),
         color='tab:orange', ls='-'),
]

# ---------------------------------------------------------------------------
# ACF empirica e di modello
# ---------------------------------------------------------------------------
def empirical_acf():
    paths = np.array(sorted(listdir(DATA_DIR)))
    if len(paths) > MAX_FILES:
        paths = paths[np.unique(np.linspace(0, len(paths) - 1, MAX_FILES).round().astype(int))]
    days = []
    for p in paths:
        df = pd.read_csv(os.path.join(DATA_DIR, p), header=None, usecols=[0, 3]).sort_values(0, kind='stable')
        days.append(np.sign(df[3].to_numpy(float)))
    print(f"ACF empirica da {len(days)} giorni, {sum(len(d) for d in days)} trade")
    return pooled_acf(days, MAX_LAG)[1:]      # lag 1..MAX_LAG


def model_acf(params, T=T_SIM, n_seeds=N_SEEDS, seed0=SEED0):
    p = dict(params)
    p['n_fast'] = int(round(p.get('n_fast', 1)))
    # stabilita' del lambda-model: lam_s < (alpha_s - 1) / alpha_s
    als = p.get('alpha_s', 1.5)
    if 'lam_s' in p:
        p['lam_s'] = min(p['lam_s'], 0.98 * (als - 1) / als)
    acfs = []
    for s in range(n_seeds):
        sig, _, _ = simulate_lmf_mixture(T, seed=seed0 + s, **p)
        acfs.append(pooled_acf([sig], MAX_LAG)[1:])
    return np.mean(acfs, axis=0)


# ---------------------------------------------------------------------------
# Binning
# ---------------------------------------------------------------------------
_edges = np.unique(np.logspace(0, np.log10(MAX_LAG + 1), N_BINS).astype(int))
BIN_LAGS = [np.arange(a, b) for a, b in zip(_edges[:-1], _edges[1:]) if b > a]
CENTERS = np.array([l.mean() for l in BIN_LAGS])
TAIL_BINS = CENTERS >= TAIL_MIN


def binned(acf):
    """acf[k-1] = C(k), k = 1..MAX_LAG  ->  media dell'ACF in ciascun bin."""
    return np.array([acf[l - 1].mean() for l in BIN_LAGS])


def log_resid(b_mod, b_emp):
    return np.log(np.maximum(b_mod, 0.0) + EPS) - np.log(np.maximum(b_emp, 0.0) + EPS)


def tail_amplitude_fixed(b, gamma=TAIL_EXP):
    """A di C = A tau^-gamma a pendenza fissata (minimi quadrati in log sui bin di coda)."""
    m = TAIL_BINS & (b > 0)
    return float(np.exp(np.mean(np.log(b[m]) + gamma * np.log(CENTERS[m]))))


def tail_free_exponent(b):
    """Pendenza gamma di C ~ tau^-gamma da una retta log-log sui bin di coda con ACF > 0."""
    m = TAIL_BINS & (b > 0)
    if m.sum() < 3:
        return np.nan
    return float(-np.polyfit(np.log(CENTERS[m]), np.log(b[m]), 1)[0])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    emp = empirical_acf()
    b_emp = binned(emp)

    cmap = plt.get_cmap('tab10')
    b_mod = []
    for i, cfg in enumerate(CONFIGS):
        print(f"[{i + 1}/{len(CONFIGS)}] {cfg['label']}: {cfg['params']}")
        b_mod.append(binned(model_acf(cfg['params'])))

    print(f"\n{'configurazione':<36}{'gamma coda':>12}")
    for cfg, bm in zip(CONFIGS, b_mod):
        print(f"{cfg['label']:<36}{tail_free_exponent(bm):>12.3f}")
    print(f"{'empirica':<36}{tail_free_exponent(b_emp):>12.3f}   (teoria: {TAIL_EXP})")

    # ---- figura ----
    if SHOW_RESIDUALS:
        fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 8), sharex=True,
                                      gridspec_kw={'height_ratios': [3, 1.3]})
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        axr = None

    lags_all = np.arange(1, MAX_LAG + 1)
    if SHOW_RAW_EMP:
        ax.loglog(lags_all, np.abs(emp), '.', color='lightgray', ms=3, label='Empirical (raw)', zorder=1)
    okp = b_emp > 0
    ax.loglog(CENTERS[okp], b_emp[okp], 'o', color='black', ms=5, label='Empirical (binned)', zorder=4)

    for i, (cfg, bm) in enumerate(zip(CONFIGS, b_mod)):
        color = cfg.get('color', cmap((i + 1) % 10))
        ls = cfg.get('ls', '-')
        m = bm > 0
        ax.loglog(CENTERS[m], bm[m], marker='s', ms=3, color=color, ls=ls, lw=1.3,
                  label=cfg['label'], zorder=3)
        if axr is not None:
            axr.semilogx(CENTERS, log_resid(bm, b_emp), marker='s', ms=3, color=color, ls=ls, lw=1.1)

    A = tail_amplitude_fixed(b_emp)
    t = np.logspace(np.log10(TAIL_MIN / 2), np.log10(MAX_LAG), 100)
    ax.loglog(t, A * t ** -TAIL_EXP, color='gray', ls=':', lw=2.0, zorder=2,
              label=rf'$\tau^{{-{TAIL_EXP}}}$ (tail, $\alpha_s=1.5$)')

    ax.set_ylim(1e-3, 1)
    ax.set_ylabel(r'ACF $C(\tau)$')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=9)
    if axr is not None:
        axr.axhline(0, color='black', lw=0.8)
        axr.set_xlabel(r'lag $\tau$')
        axr.set_ylabel(r'$\ln C_{mod} - \ln C_{emp}$ (binned)')
        axr.grid(True, which='both', alpha=0.3)
    else:
        ax.set_xlabel(r'lag $\tau$')

    plt.tight_layout()
    path = os.path.join(OUT_DIR, OUT_NAME)
    fig.savefig(path, dpi=300)
    print("salvato:", path)


if __name__ == '__main__':
    main()