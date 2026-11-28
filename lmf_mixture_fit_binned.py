"""
Mostra che servono TUTTE e tre le componenti di lmf_mixture_burst per descrivere l'ACF dei segni.
Tre modelli, ciascuno ricalibrato separatamente sulla stessa ACF empirica:

  full         : lenta (lambda-model, alpha_s=1.5) + veloce + rumore + raffiche
  lambda+burst : SOLO lenta + rumore + raffiche            (q = 0, niente veloce)
  fast+slow    : lenta + veloce + rumore, SENZA raffiche   (p_burst = 0)

Il FIT viene fatto sull'ACF BINNATA (bin log-spaziati, media dei lag e dell'ACF nel bin).
Empirica e modelli sono binnati con gli STESSI bin; la perdita e' la somma dei quadrati dei
residui log sui bin con centro <= FIT_LAG_MAX. Nel grafico compare la coda teorica
C(tau) = A * tau^-0.5 (alpha_s = 1.5), con A stimata sulla coda empirica a pendenza fissata;
per empirica e modelli viene stimato anche l'esponente di coda libero.

Output (images/acf/): lmf_mixture_necessity_binned.png / .json
Uso: python lmf_mixture_necessity_binned.py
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

# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------
MODEL = ''                                   # '' = dati reali (database/data); altrimenti database/data_{MODEL}
DATA_DIR = os.path.join('database', 'data' + (f'_{MODEL}' if MODEL else ''))
OUT_DIR = os.path.join('images', 'acf')
MAX_FILES = 248
MAX_LAG = 1000
EPS = 1e-3                                   # pavimento per la perdita

ALPHA_S = 1.5
P_GEOM = 0.6                                 # parametro geometrico della lunghezza delle raffiche (fissato)
FIT_LAG_MAX = 1000
T_SIM = 10_000_000                           # lunghezza delle simulazioni durante la ricerca
N_RANDOM = 150                               # valutazioni della ricerca casuale
N_REFINE = 80                                # valutazioni massime di Nelder-Mead
T_FINAL = 10_000_000                         # simulazione finale per il grafico
N_SEEDS_FINAL = 3                            # media su piu' seed per la valutazione finale

N_BINS = 40                                  # numero di edge dei bin log-spaziati
TAIL_MIN = 10                                # coda: bin con centro in [TAIL_MIN, MAX_LAG]
TAIL_EXP = 0.5                               # esponente teorico della coda (= alpha_s - 1)

NAMES = ['q', 'n_fast', 'alpha_f', 'lam_s', 'p_rand', 'p_burst', 'alpha_s']
LO = np.array([0.2, 2, 2.0, 0.15, 0.0, 0.0, ALPHA_S])
HI = np.array([0.9, 10, 5.0, 0.33, 0.3, 0.7, ALPHA_S])

# Per ogni modello: parametri fissati e liberi (indici in NAMES)
MODELS = {
    'full':         dict(label='LMF mixture (slow + fast + burst)',
                         fixed={}, free=[0, 2, 3, 4, 5], color='tab:red', ls='-'),
    'lambda+burst': dict(label=r'$\lambda$-model + burst (no fast)',
                         fixed={0: 0.0, 1: 1, 2: 3.0}, free=[3, 4, 5], color='tab:green', ls='--'),
    'fast+slow':    dict(label='slow + fast, no burst',
                         fixed={5: 0.0}, free=[0, 2, 3, 4], color='tab:purple', ls='-.'),
}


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


def model_acf(theta, T, seed):
    q, nf, af, ls, pr, pb, als = theta
    if q + pr >= 0.98:
        return None
    s, _, _ = simulate_lmf_mixture(T, q=q, n_fast=int(round(nf)), alpha_f=af, alpha_s=als,
                                   lam_s=min(ls, 0.98 * (als - 1) / als),
                                   p_rand=pr, p_burst=pb, p_geom=P_GEOM, seed=seed)
    return pooled_acf([s], MAX_LAG)[1:]


def build_theta(spec, z, n_fast):
    th = np.array([0.5, n_fast, 3.0, 0.3, 0.02, 0.2, ALPHA_S], dtype=float)
    for i, v in spec['fixed'].items():
        th[i] = v
    th[spec['free']] = z
    th[6] = ALPHA_S
    th[1] = n_fast if 1 not in spec['fixed'] else spec['fixed'][1]
    lo, hi = LO.copy(), HI.copy()
    for i, v in spec['fixed'].items():        # i parametri fissati non vanno clippati ai bound di default
        lo[i] = hi[i] = v
    return np.clip(th, lo, hi)


def final_acf(theta):
    """ACF media su N_SEEDS_FINAL simulazioni lunghe (riduce il rumore statistico)."""
    return np.mean([model_acf(theta, T_FINAL, 100 + s) for s in range(N_SEEDS_FINAL)], axis=0)


# ---------------------------------------------------------------------------
# Binning
# ---------------------------------------------------------------------------
_edges = np.unique(np.logspace(0, np.log10(MAX_LAG + 1), N_BINS).astype(int))
BIN_LAGS = [np.arange(a, b) for a, b in zip(_edges[:-1], _edges[1:]) if b > a]
CENTERS = np.array([l.mean() for l in BIN_LAGS])
FIT_BINS = CENTERS <= FIT_LAG_MAX
TAIL_BINS = CENTERS >= TAIL_MIN


def binned(acf):
    """acf[k-1] = C(k), k = 1..MAX_LAG  ->  media dell'ACF in ciascun bin."""
    return np.array([acf[l - 1].mean() for l in BIN_LAGS])


def log_resid(b_mod, b_emp):
    return np.log(np.maximum(b_mod, 0.0) + EPS) - np.log(np.maximum(b_emp, 0.0) + EPS)


# ---------------------------------------------------------------------------
# Fit sui dati binnati
# ---------------------------------------------------------------------------
def loss_binned(theta, b_emp, T=T_SIM, seed=1):
    a = model_acf(theta, T, seed)
    if a is None:
        return 1e9
    d = log_resid(binned(a), b_emp)
    return float(np.sum(d[FIT_BINS] ** 2))


def fit_model(name, spec, b_emp, rng):
    free = spec['free']
    best = (1e18, None, 1)
    print(f"\n=== {name}: ricerca casuale su {[NAMES[i] for i in free]} (fit su ACF binnata) ===")
    t0 = time.time()
    for i in range(N_RANDOM):
        z = LO[free] + (HI[free] - LO[free]) * rng.random(len(free))
        n_fast = int(rng.integers(int(LO[1]), int(HI[1]) + 1))
        l = loss_binned(build_theta(spec, z, n_fast), b_emp)
        if l < best[0]:
            best = (l, z.copy(), n_fast)
            print(f"  [{i + 1}/{N_RANDOM}] loss {l:.3f}  " +
                  " ".join(f"{NAMES[j]}={v:.3g}" for j, v in zip(free, z)) + f" n_fast={n_fast}")
    _, z0, n_fast = best
    f = lambda z: loss_binned(build_theta(spec, z, n_fast), b_emp)
    res = minimize(f, z0, method='Nelder-Mead', options=dict(maxfev=N_REFINE, xatol=1e-3, fatol=1e-3))
    print(f"  loss finale {res.fun:.3f}  ({time.time() - t0:.0f}s)")
    return build_theta(spec, res.x, n_fast)


# ---------------------------------------------------------------------------
# Coda
# ---------------------------------------------------------------------------
def tail_free_exponent(b):
    """Pendenza gamma di C ~ tau^-gamma da una retta log-log sui bin di coda con ACF > 0."""
    m = TAIL_BINS & (b > 0)
    if m.sum() < 3:
        return np.nan
    return float(-np.polyfit(np.log(CENTERS[m]), np.log(b[m]), 1)[0])


def tail_amplitude_fixed(b, gamma=TAIL_EXP):
    """A di C = A tau^-gamma a pendenza fissata (minimi quadrati in log sui bin di coda)."""
    m = TAIL_BINS & (b > 0)
    return float(np.exp(np.mean(np.log(b[m]) + gamma * np.log(CENTERS[m]))))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    emp = empirical_acf()
    b_emp = binned(emp)
    rng = np.random.default_rng(0)

    out, b_mod = {}, {}
    n_pts = int(FIT_BINS.sum())
    for name, spec in MODELS.items():
        theta = fit_model(name, spec, b_emp, rng)
        a = final_acf(theta)
        bm = binned(a)
        b_mod[name] = bm
        d = log_resid(bm, b_emp)
        sse = float(np.sum(d[FIT_BINS] ** 2))
        k = len(spec['free']) + (1 if 1 not in spec['fixed'] else 0)
        out[name] = dict(
            params={n: (int(v) if n == 'n_fast' else float(v)) for n, v in zip(NAMES, theta)},
            n_free_params=k,
            loss_fit_bins=sse,
            loss_all_bins=float(np.sum(d ** 2)),
            loss_tail_bins_gt_fit=float(np.sum(d[~FIT_BINS] ** 2)),
            aic_approx=float(n_pts * np.log(sse / n_pts) + 2 * k),
            tail_exponent_free=tail_free_exponent(bm),
        )

    A = tail_amplitude_fixed(b_emp)
    emp_gamma = tail_free_exponent(b_emp)
    out['_empirical'] = dict(tail_exponent_free=emp_gamma, tail_amplitude_fixed_slope=A,
                             tail_exponent_theory=TAIL_EXP)
    with open(os.path.join(OUT_DIR, 'lmf_mixture_necessity_binned.json'), 'w') as fh:
        json.dump(out, fh, indent=2)

    print("\n" + "=" * 86)
    print(f"{'modello':<14}{'k':>3}{'loss(fit)':>12}{'loss(tutti)':>13}{'loss(>fit)':>12}{'AIC~':>9}{'gamma coda':>12}")
    for n in MODELS:
        r = out[n]
        print(f"{n:<14}{r['n_free_params']:>3}{r['loss_fit_bins']:>12.3f}{r['loss_all_bins']:>13.3f}"
              f"{r['loss_tail_bins_gt_fit']:>12.3f}{r['aic_approx']:>9.2f}{r['tail_exponent_free']:>12.3f}")
    print(f"{'empirica':<14}{'':>3}{'':>12}{'':>13}{'':>12}{'':>9}{emp_gamma:>12.3f}   (teoria: {TAIL_EXP})")
    print("=" * 86)
    for n in MODELS:
        print(n, json.dumps(out[n]['params']))

    # ---- figura ----
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1.3]})
    lags_all = np.arange(1, MAX_LAG + 1)
    ax.loglog(lags_all, np.abs(emp), '.', color='lightgray', ms=3, label='Empirical (raw)', zorder=1)
    okp = b_emp > 0
    ax.loglog(CENTERS[okp], b_emp[okp], 'o', color='black', ms=5, label='Empirical (binned)', zorder=4)
    for n, spec in MODELS.items():
        m = b_mod[n] > 0
        ax.loglog(CENTERS[m], b_mod[n][m], marker='s', ms=3, color=spec['color'], ls=spec['ls'], lw=1.3,
                  label=spec['label'], zorder=3)
        axr.semilogx(CENTERS, log_resid(b_mod[n], b_emp), marker='s', ms=3, color=spec['color'],
                     ls=spec['ls'], lw=1.1)
    t = np.logspace(np.log10(TAIL_MIN / 2), np.log10(MAX_LAG), 100)
    ax.loglog(t, A * t ** -TAIL_EXP, color='gray', ls=':', lw=2.0, zorder=2,
              label=rf'$\tau^{{-{TAIL_EXP}}}$ (tail, $\alpha_s=1.5$)')
    for a_ in (ax, axr):
        a_.axvline(FIT_LAG_MAX, color='gray', ls=':', lw=0.8)
    axr.axhline(0, color='black', lw=0.8)
    ax.set_ylim(1e-3, 1)
    ax.set_ylabel(r'ACF $C(\tau)$')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=9)
    axr.set_xlabel(r'lag $\tau$')
    axr.set_ylabel(r'$\ln C_{mod} - \ln C_{emp}$ (binned)')
    axr.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'lmf_mixture_necessity_binned.png')
    fig.savefig(path, dpi=300)
    print("salvato:", path)


if __name__ == '__main__':
    main()