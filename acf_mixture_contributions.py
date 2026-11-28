"""
acf_contributions.py
====================
Contributo di ordini veloci, ordini lenti e raffiche all'ACF dei segni di lmf_mixture_burst.

Scomposizione (esatta, additiva)
--------------------------------
Ogni stampa appartiene a UNA categoria k:
    slow  : stampa "originale" della popolazione lenta
    fast  : stampa "originale" della popolazione veloce
    burst : copie aggiuntive create dalle raffiche (B-1 repliche dell'evento, per fast e slow)
    noise : trade casuale (id = -1)
Sia x_k(t) = s(t) * 1[categoria(t) = k], cosi' s = sum_k x_k. Allora

    C(tau) = Cov(s_t, s_{t+tau}) = sum_k C_k(tau),
    C_k(tau) = 1/2 [ Cov(x_k(t), s(t+tau)) + Cov(s(t), x_k(t+tau)) ].

C_k(tau) e' la parte dell'autocovarianza "dovuta" alle stampe della categoria k (include i termini
incrociati con le altre categorie, divisi equamente). Tutto e' normalizzato con C(0) totale, quindi
la somma delle curve e' l'ACF totale (come in acf.py: autocovarianze per serie, poi rapporto globale).

Nota: la categoria 'burst' richiede un flag che lmf_mixture_burst.simulate_lmf_mixture non restituisce;
qui il kernel e' una copia di _sim con un array in piu' (stesso ordine di chiamate al RNG, quindi stessi
segni a parita' di seed: viene verificato all'avvio).

Uso:  python acf_contributions.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.optimize import curve_fit

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent))
from lmf_mixture_burst import simulate_lmf_mixture

plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 20,
    'axes.labelsize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 14
})

# ══════════════════════════════════════════════════════════════════════════════
# PARAMETRI
# ══════════════════════════════════════════════════════════════════════════════
PARAMS = dict(q=0.7587030311335041, n_fast=3, alpha_f=2.742052474587884, alpha_s=1.5,
              lam_s=0.3110579604572621, p_rand=0.01785240871261322,
              p_burst=0.23695487800758802, p_geom=0.6)

N_STEPS = 10_000_000      # trade per serie ("giorno")
N_RUNS = 1              # serie indipendenti, poi ACF pooled come in acf.py
MAX_LAG = 5_000
SEED = 123
SHOW_NOISE = False       # il rumore contribuisce (quasi) solo a lag 0: di default non e' disegnato

# categorie
SLOW, FAST, BURST, NOISE = 0, 1, 2, 3
CAT_NAMES = {SLOW: 'Slow orders', FAST: 'Fast orders', BURST: 'Bursts', NOISE: 'Noise'}
CAT_COLORS = {SLOW: 'tab:blue', FAST: 'tab:orange', BURST: 'tab:green', NOISE: 'tab:gray'}


# ══════════════════════════════════════════════════════════════════════════════
# SIMULATORE (copia di lmf_mixture_burst._sim con flag di raffica)
# ══════════════════════════════════════════════════════════════════════════════
@njit(cache=True)
def _sim_flags(T, q, n_fast, alpha_f, alpha_s, lam_s, p_rand, p_burst, p_geom, seed):
    np.random.seed(seed)
    nid = 0
    f_side = np.zeros(n_fast, np.int8); f_rem = np.zeros(n_fast, np.int64); f_id = np.zeros(n_fast, np.int64)
    for i in range(n_fast):
        f_side[i] = 1 if np.random.random() < 0.5 else -1
        f_rem[i] = int(np.random.pareto(alpha_f) + 1); f_id[i] = nid; nid += 1
    cap = 400000
    s_side = np.zeros(cap, np.int8); s_rem = np.zeros(cap, np.int64); s_id = np.zeros(cap, np.int64); n = 0

    sign = np.zeros(T, np.int8)
    origin = np.zeros(T, np.int8)       # 0 rumore, 1 veloce, 2 lenta
    is_burst = np.zeros(T, np.bool_)    # True per le COPIE della raffica (non per la stampa originale)

    k = 0
    while k < T:
        u = np.random.random()
        if u < p_rand:
            sg = 1 if np.random.random() < 0.5 else -1; ident = -1; typ = 0
        elif u < p_rand + q:
            i = np.random.randint(0, n_fast)
            sg = f_side[i]; ident = f_id[i]; f_rem[i] -= 1; typ = 1
            if f_rem[i] <= 0:
                f_side[i] = 1 if np.random.random() < 0.5 else -1
                f_rem[i] = int(np.random.pareto(alpha_f) + 1); f_id[i] = nid; nid += 1
        else:
            if n == 0 or np.random.random() < lam_s:
                if n < cap:
                    s_side[n] = 1 if np.random.random() < 0.5 else -1
                    s_rem[n] = int(np.random.pareto(alpha_s) + 1); s_id[n] = nid; nid += 1; n += 1
            i = np.random.randint(0, n)
            sg = s_side[i]; ident = s_id[i]; s_rem[i] -= 1; typ = 2
            if s_rem[i] <= 0:
                n -= 1; s_side[i] = s_side[n]; s_rem[i] = s_rem[n]; s_id[i] = s_id[n]
        B = 1
        if typ > 0 and ident >= 0 and np.random.random() < p_burst:
            B = 2
            while np.random.random() > p_geom:
                B += 1
        for b in range(B):
            if k < T:
                sign[k] = sg
                origin[k] = typ
                is_burst[k] = b > 0
                k += 1
    return sign, origin, is_burst


def simulate_with_categories(n_steps, seed, **p):
    """Ritorna (segni float, categoria int8 in {SLOW, FAST, BURST, NOISE})."""
    s, o, bflag = _sim_flags(int(n_steps), float(p['q']), int(p['n_fast']), float(p['alpha_f']),
                             float(p['alpha_s']), float(p['lam_s']), float(p['p_rand']),
                             float(p['p_burst']), float(p['p_geom']), int(seed))
    cat = np.where(o == 2, SLOW, np.where(o == 1, FAST, NOISE)).astype(np.int8)
    cat[bflag] = BURST
    return s.astype(float), cat


# ══════════════════════════════════════════════════════════════════════════════
# ACF E CONTRIBUTI (pooled, FFT)
# ══════════════════════════════════════════════════════════════════════════════
def autocov_contributions(signs, cat, nlags):
    """Autocovarianza totale e contributi C_k(tau) per categoria, normalizzati per N (stimatore biased,
    come in acf.py). Ritorna (total[0..nlags], {k: C_k[0..nlags]})."""
    n = len(signs)
    nfft = 2 * n                                   # zero-padding: niente wrap-around circolare
    sd = signs - signs.mean()
    Fs = np.fft.rfft(sd, n=nfft)
    total = np.fft.irfft(Fs * np.conj(Fs))[:nlags + 1] / n

    parts = {}
    for k in (SLOW, FAST, BURST, NOISE):
        x = np.where(cat == k, signs, 0.0)
        x = x - x.mean()
        Fx = np.fft.rfft(x, n=nfft)
        c1 = np.fft.irfft(np.conj(Fx) * Fs)[:nlags + 1]    # sum_t x_k(t) s(t+tau)
        c2 = np.fft.irfft(np.conj(Fs) * Fx)[:nlags + 1]    # sum_t s(t) x_k(t+tau)
        parts[k] = 0.5 * (c1 + c2) / n
    return total, parts


def pooled_contributions(n_runs, n_steps, nlags, seed, params):
    tot = np.zeros(nlags + 1)
    parts = {k: np.zeros(nlags + 1) for k in (SLOW, FAST, BURST, NOISE)}
    for r in range(n_runs):
        s, cat = simulate_with_categories(n_steps, seed + r, **params)
        if r == 0:                                  # verifica: stessi segni del simulatore originale
            s_ref, _, _ = simulate_lmf_mixture(n_steps, seed=seed, **params)
            assert np.array_equal(s, s_ref), "il kernel locale non coincide con lmf_mixture_burst"
            print("check OK: segni identici a simulate_lmf_mixture")
        t, p = autocov_contributions(s, cat, nlags)
        tot += t
        for k in parts:
            parts[k] += p[k]
        print(f"  run {r + 1}/{n_runs}  quote: " + ", ".join(
            f"{CAT_NAMES[k]} {100 * np.mean(cat == k):.1f}%" for k in (SLOW, FAST, BURST, NOISE)))
    c0 = tot[0]
    resid = np.abs(sum(parts.values()) - tot).max() / c0
    print(f"scarto massimo somma contributi vs totale (relativo a C(0)): {resid:.2e}")
    return tot / c0, {k: v / c0 for k, v in parts.items()}


# ══════════════════════════════════════════════════════════════════════════════
# BINNING E FIT (come in acf.py)
# ══════════════════════════════════════════════════════════════════════════════
def log_bin(values, max_lag, num_bins=50):
    lags = np.arange(1, max_lag + 1)
    vals = values[1:]
    edges = np.unique(np.logspace(0, np.log10(max_lag), num_bins).astype(int))
    xc, yc = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (lags >= a) & (lags < b)
        if m.any():
            xc.append(lags[m].mean())
            yc.append(vals[m].mean())
    return np.array(xc), np.array(yc)


def log_power_law(log_x, log_A, delta):
    return log_A + delta * log_x


def power_law(x, A, delta):
    return A * x ** delta


# ══════════════════════════════════════════════════════════════════════════════
# PLOT
# ══════════════════════════════════════════════════════════════════════════════
def plot_contributions(total, parts, max_lag, params, save_dir=os.path.join('images', 'acf')):
    lags = np.arange(1, max_lag + 1)
    cats = [SLOW, FAST, BURST] + ([NOISE] if SHOW_NOISE else [])

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(9, 10), sharex=True,
                                  gridspec_kw={'height_ratios': [3, 1.6], 'hspace': 0.08})

    # ── pannello alto: ACF totale e contributi (log-log, solo valori > 0) ──
    valid = total[1:] > 0
    ax.plot(lags[valid], total[1:][valid], color='tab:blue', marker='o', linestyle='', markersize=4,
            markeredgecolor='white', markeredgewidth=0.4, alpha=0.35, label='Raw ACF (total)')

    xb, yb = log_bin(total, max_lag)
    ax.plot(xb, yb, color='black', marker='o', linestyle='-', lw=2.0, label='Binned ACF (total)')

    # fit della coda del totale, come in acf.py (10 <= tau < 1000)
    m = (xb >= 100) & (xb < 10000) & (yb > 0)
    popt, pcov = curve_fit(log_power_law, np.log10(xb[m]), np.log10(yb[m]))
    A_fit, delta_fit = 10 ** popt[0], popt[1]
    delta_err = np.sqrt(np.diag(pcov))[1]
    ax.plot(xb[m], power_law(xb[m], A_fit, delta_fit), color='red', lw=2.0, ls='--',
            label=rf'Total fit $\gamma_{{ACF}}={-delta_fit:.3f} \pm {delta_err:.3f}$')
    print(f"\nFit coda ACF totale: gamma = {-delta_fit:.4f} ± {delta_err:.4f} "
          f"(teorico slow: alpha_s - 1 = {params['alpha_s'] - 1:.2f})")

    for k in cats:
        xk, yk = log_bin(parts[k], max_lag)
        pos = yk > 0
        ax.plot(xk[pos], yk[pos], color=CAT_COLORS[k], marker='s', markersize=4, lw=1.5,
                label=f'{CAT_NAMES[k]}')
        # lag in cui il contributo e' negativo: segnalati in console
        if (~pos).any():
            print(f"  {CAT_NAMES[k]}: contributo binnato <= 0 in {(~pos).sum()} bin "
                  f"(non visibili in scala log)")

    ref = total[1] * lags ** (-(params['alpha_s'] - 1.0))
    ax.plot(lags, ref, color='black', lw=1.0, ls=':', label=rf"$\tau^{{-{params['alpha_s'] - 1:.2f}}}$")

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylabel('ACF')
    ax.grid(True, which='both', ls='--', alpha=0.5)
    ax.legend(fontsize=9, loc='upper right')
    plt.setp(ax.get_xticklabels(), visible=False)

    # ── pannello basso: quota di ciascun contributo sul totale ──
    for k in cats:
        xk, yk = log_bin(parts[k], max_lag)
        _, yt = log_bin(total, max_lag)
        axr.plot(xk, yk / yt, color=CAT_COLORS[k], marker='s', markersize=4, lw=1.5, label=CAT_NAMES[k])
    axr.axhline(0, color='black', lw=0.8)
    axr.axhline(1, color='black', lw=0.8, ls=':')
    axr.set_xscale('log')
    axr.set_xlabel(r'Lag $\tau$')
    axr.set_ylabel(r'$C_k(\tau) / C(\tau)$')
    axr.grid(True, which='both', ls='--', alpha=0.5)
    axr.legend(fontsize=9, loc='center right')

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, 'acf_mixture_contributions.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    print(f"Figura salvata in: {path}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print(f"Simulazione: {N_RUNS} serie x {N_STEPS:,} trade, max_lag={MAX_LAG}")
    total, parts = pooled_contributions(N_RUNS, N_STEPS, MAX_LAG, SEED, PARAMS)
    plot_contributions(total, parts, MAX_LAG, PARAMS)