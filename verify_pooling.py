"""
verify_pooling.py
=================
Verifica grafica che la procedura di pooling (acf.pooled_acf) funzioni, su una serie nota:
il lambda-model LMF (lmf.simulate_lmf_lambda), per cui C(tau) ~ tau^-(alpha-1).

Tre stime dell'ACF a parita' di numero totale di trade T_tot = N_SERIES * N_SHORT:

  1) LONG       : UNA serie lunga di T_tot trade, ACF con pooled_acf([serie])   (riferimento)
  2) SEGMENTS   : la STESSA serie lunga tagliata in N_SERIES segmenti da N_SHORT trade, pooled_acf(segmenti)
                  -> isola l'effetto della procedura di pooling (stessi dati, solo tagliati in "giorni")
  3) INDEPENDENT: N_SERIES simulazioni indipendenti da N_SHORT trade (burst-in scartato), pooled_acf(...)
                  -> il caso reale (giorni diversi); stessa legge, realizzazioni diverse

Attese: LONG e SEGMENTS coincidono fino a effetti di bordo O(tau / N_SHORT) (ogni taglio perde
le coppie a cavallo e la media e' tolta per segmento); INDEPENDENT coincide entro il rumore
statistico ~ 1/sqrt(T_tot). Il pannello dei residui mostra le differenze con la banda di rumore.

Output: images/acf/verify_pooling.png
Uso: python verify_pooling.py
"""
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lmf import simulate_lmf_lambda
from acf import pooled_acf

# ---------------------------------------------------------------------------
# Parametri
# ---------------------------------------------------------------------------
ALPHA = 1.5                 # esponente di coda dei metaordini  -> C(tau) ~ tau^-(ALPHA-1)
LAM = 0.3                   # prob. di arrivo di un nuovo metaordine (< (alpha-1)/alpha = 0.333)
N_SERIES = 200               # numero di serie corte (= "giorni")
N_SHORT = 100_000           # trade per serie corta (>> MAX_LAG)
BURN_IN = 20_000            # trade scartati all'inizio di ogni simulazione (transitorio del pool)
MAX_LAG = 1000
SEED = 123
N_BINS = 40                 # edge dei bin log-spaziati
OUT_DIR = os.path.join('images', 'acf')
OUT_NAME = 'verify_pooling.png'


# ---------------------------------------------------------------------------
def simulate(n, seed):
    """Serie di segni (float +-1) di lunghezza n dal lambda-model, burn-in scartato."""
    np.random.seed(seed)                    # lmf.py usa il generatore globale di numpy
    flow, _, _ = simulate_lmf_lambda(ALPHA, LAM, n + BURN_IN)
    return flow[BURN_IN:].astype(float)


_edges = np.unique(np.logspace(0, np.log10(MAX_LAG + 1), N_BINS).astype(int))
BIN_LAGS = [np.arange(a, b) for a, b in zip(_edges[:-1], _edges[1:]) if b > a]
CENTERS = np.array([l.mean() for l in BIN_LAGS])


def binned(acf):
    """acf[k-1] = C(k) -> media in ciascun bin log-spaziato."""
    return np.array([acf[l - 1].mean() for l in BIN_LAGS])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    T_tot = N_SERIES * N_SHORT
    lags = np.arange(1, MAX_LAG + 1)
    t0 = time.time()

    # 1) serie unica lunga
    print(f"Simulo la serie lunga: {T_tot:,} trade ...")
    long_s = simulate(T_tot, SEED)
    acf_long = pooled_acf([long_s], MAX_LAG)[1:]

    # 2) la stessa serie, tagliata in segmenti
    segments = [long_s[i * N_SHORT:(i + 1) * N_SHORT] for i in range(N_SERIES)]
    acf_seg = pooled_acf(segments, MAX_LAG)[1:]

    # 3) serie corte indipendenti
    print(f"Simulo {N_SERIES} serie indipendenti da {N_SHORT:,} trade ...")
    indep = [simulate(N_SHORT, SEED + 1 + i) for i in range(N_SERIES)]
    acf_ind = pooled_acf(indep, MAX_LAG)[1:]
    print(f"Fatto in {time.time() - t0:.0f}s")

    # confronto numerico
    noise = 1.0 / np.sqrt(T_tot)
    d_seg = acf_seg - acf_long
    d_ind = acf_ind - acf_long
    print(f"\nRumore statistico atteso ~ 1/sqrt(T_tot) = {noise:.2e}")
    print(f"SEGMENTS    - LONG: max|diff| = {np.abs(d_seg).max():.2e}, rms = {np.sqrt(np.mean(d_seg ** 2)):.2e}")
    print(f"INDEPENDENT - LONG: max|diff| = {np.abs(d_ind).max():.2e}, rms = {np.sqrt(np.mean(d_ind ** 2)):.2e}")
    print("\nlag          " + " ".join(f"{l:9d}" for l in (1, 2, 5, 10, 50, 100, 300, 1000)))
    for nm, a in (('LONG', acf_long), ('SEGMENTS', acf_seg), ('INDEPENDENT', acf_ind)):
        print(f"{nm:<12} " + " ".join(f"{a[l - 1]:9.4f}" for l in (1, 2, 5, 10, 50, 100, 300, 1000)))

    # ---- figura ----
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 8), sharex=True,
                                  gridspec_kw={'height_ratios': [3, 1.3]})
    series = (('Single long series', acf_long, 'black', '-', 'o'),
              ('Pooled: same series cut in segments', acf_seg, 'tab:red', '--', 's'),
              ('Pooled: independent short series', acf_ind, 'tab:blue', '-.', '^'))
    for label, a, color, ls, mk in series:
        b = binned(a)
        m = b > 0
        ax.loglog(CENTERS[m], b[m], marker=mk, ms=4, color=color, ls=ls, lw=1.3, label=label)

    ref = binned(acf_long)
    ok = (CENTERS >= 10) & (ref > 0)
    A = np.exp(np.mean(np.log(ref[ok]) + (ALPHA - 1) * np.log(CENTERS[ok])))
    t = np.logspace(0.5, np.log10(MAX_LAG), 100)
    ax.loglog(t, A * t ** -(ALPHA - 1), color='gray', ls=':', lw=2.0,
              label=rf'$\tau^{{-{ALPHA - 1:g}}}$ (theory)')
    ax.set_ylim(1e-3, 1)
    ax.set_ylabel(r'ACF $C(\tau)$')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=9)

    # residui (non binnati sui singoli lag sarebbero troppo rumorosi: si usano i bin) + banda di rumore
    r_seg = binned(acf_seg) - binned(acf_long)
    r_ind = binned(acf_ind) - binned(acf_long)
    axr.semilogx(CENTERS, r_seg, marker='s', ms=3, color='tab:red', ls='--', lw=1.1, label='segments - long')
    axr.semilogx(CENTERS, r_ind, marker='^', ms=3, color='tab:blue', ls='-.', lw=1.1, label='independent - long')
    axr.axhline(0, color='black', lw=0.8)
    axr.axhspan(-noise, noise, color='gray', alpha=0.2, label=r'$\pm 1/\sqrt{T_{tot}}$')
    axr.set_xlabel(r'lag $\tau$')
    axr.set_ylabel(r'$C_{pool} - C_{long}$ (binned)')
    axr.grid(True, which='both', alpha=0.3)
    axr.legend(fontsize=8)

    fig.suptitle(rf'Pooling check: $\lambda$-model, $\alpha={ALPHA}$, $\lambda={LAM}$, '
                 rf'{N_SERIES} x {N_SHORT:,} trade', fontsize=11)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, OUT_NAME)
    fig.savefig(path, dpi=300)
    print("\nsalvato:", path)


if __name__ == '__main__':
    main()