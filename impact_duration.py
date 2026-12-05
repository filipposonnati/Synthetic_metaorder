"""
impact_duration.py
==================
Indipendenza dell'impatto dei metaordini dalla durata (focalizzato sul picco):

    punti      : media di I(Q) / sqrt(Q) in bin logaritmici di durata
                 (I = MetaImpact gia' in unita' di sigma_D, Q = MetaVolume = Q/V_D)
    istogramma : distribuzione delle durate (conteggio o frazione di metaordini per bin)

Due definizioni di durata, una figura ciascuna:
    1) tempo fisico       : EndTime - BeginTime, in minuti
    2) tempo di volume    : TradedVolume = V_P/V_D, volume scambiato dal mercato
                            tra il primo e l'ultimo figlio del metaordine
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 18,
    'axes.labelsize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11
})

# ==========================================
# CONFIGURAZIONE
# ==========================================
model = ''                   # '' = dati reali (database/meta)
algorithm = 'maitrier'       # 'maitrier', 'lmf' o 's'
nb_traders = 20
kind = 'power'          # 'uniform' = trader omogenei, come nella Fig. 5.3
exponent = 2.0
pareto_exp = 1.5
conf_override = None         # es. 's_lam0.4_hmmL_1.5' per scegliere il file a mano

MIN_NB_CHILD = 1             # tiene NbChild > MIN_NB_CHILD
N_BINS = 80                  # numero di bin logaritmici nella zona del picco
MIN_SAMPLES = 10             # bin con meno metaordini: punto non disegnato
EXCLUDE_PI_ONE = True       # True: esclude i metaordini con pi == 1 (TradedVolume == MetaVolume)
HIST_DENSITY = False         # False: conteggio grezzo; True: frazione su len(x_all)

output_dir = os.path.join('images', 'impact_duration')


# ==========================================
# DATI
# ==========================================
def build_conf():
    if conf_override:
        return conf_override
    if algorithm == 'maitrier':
        if nb_traders == 1:
            return f'{nb_traders}'
        if kind == 'uniform':
            return f'{nb_traders}_{kind}'
        return f'{nb_traders}_{kind}_{exponent}'
    if algorithm == 'lmf':
        return 'lmf'
    if algorithm == 's':
        return f's_{nb_traders}_lmf_{pareto_exp}'
    raise ValueError(f'algorithm sconosciuto: {algorithm!r}')


def _select_participation(df, col='ParticipationRate', exclude_pi_one=True):
    """Selezione sul participation rate come in part_rate.py."""
    pr = df[col].to_numpy(dtype=float)
    keep = np.isfinite(pr) & (pr > 0)
    if exclude_pi_one:
        keep &= ~np.isclose(pr, 1.0, rtol=1e-9, atol=0.0)
        keep &= pr < 1.0
    return df[keep].copy()


def load_meta(dir_path, path, exclude_pi_one=EXCLUDE_PI_ONE):
    data_path = os.path.join(dir_path, f'{path}_{MIN_NB_CHILD}.csv')
    if not os.path.exists(data_path):
        data_path = os.path.join(dir_path, f'{path}.csv')

    meta = pd.read_csv(data_path, sep=',',
                       usecols=['BeginTime', 'EndTime', 'MetaVolume', 'MetaImpact',
                                'TradedVolume', 'NbChild'])
    for col in ('BeginTime', 'EndTime'):
        # format='ISO8601': accetta righe con e senza frazioni di secondo
        meta[col] = pd.to_datetime(meta[col], format='ISO8601')

    meta = meta[(meta['NbChild'] > MIN_NB_CHILD) & (meta['MetaVolume'] > 0)].copy()
    meta['Ratio'] = meta['MetaImpact'] / np.sqrt(meta['MetaVolume'])
    meta['DurationMin'] = (meta['EndTime'] - meta['BeginTime']).dt.total_seconds() / 60.0
    meta['ParticipationRate'] = meta['MetaVolume'] / meta['TradedVolume']
    meta = meta.replace([np.inf, -np.inf], np.nan).dropna(subset=['Ratio', 'ParticipationRate'])

    n_before = len(meta)
    meta = _select_participation(meta, 'ParticipationRate', exclude_pi_one=exclude_pi_one)
    print(f'Caricati {len(meta)} / {n_before} metaordini da {data_path} (exclude_pi_one={exclude_pi_one})')
    return meta


# ==========================================
# PLOT
# ==========================================
def plot_impact_vs_duration(meta, column, xlabel, save_path, xlim, ylim, density=False):
    valid = meta[meta[column] > 0]       # asse logaritmico: durate nulle escluse
    n_drop = len(meta) - len(valid)
    if n_drop:
        print(f'[{column}] esclusi {n_drop} metaordini con durata <= 0')
    if valid.empty:
        print(f'[{column}] nessun dato valido')
        return

    x_all = valid[column].to_numpy(dtype=float)
    x_min, x_max = xlim
    peak_df = valid[(valid[column] >= x_min) & (valid[column] <= x_max)]
    x = peak_df[column].to_numpy(dtype=float)

    bins = np.logspace(np.log10(x_min), np.log10(x_max), N_BINS + 1)
    idx = np.clip(np.searchsorted(bins, x, side='right') - 1, 0, N_BINS - 1)

    grouped = peak_df.groupby(idx).agg(
        x_mean=(column, 'mean'),
        ratio_mean=('Ratio', 'mean'),
        ratio_std=('Ratio', 'std'),
        count=('Ratio', 'count'),
    )
    grouped['ratio_sem'] = grouped['ratio_std'] / np.sqrt(grouped['count'])
    shown = grouped[grouped['count'] >= MIN_SAMPLES]

    fig, ax1 = plt.subplots(figsize=(9, 6.5))
    ax2 = ax1.twinx()

    # Istogramma nella zona del picco
    counts, _ = np.histogram(x, bins=bins)
    hist_values = (counts / len(x_all)) if density else counts
    hist_label = 'Meta-orders density' if density else 'Meta-orders count'
    ax2.bar(bins[:-1], hist_values, width=np.diff(bins), align='edge',
            color='lightgray', edgecolor='darkgray', linewidth=0.3, alpha=0.8,
            label=hist_label)

    # I punti (asse sinistro) devono stare sopra l'istogramma
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    ax1.errorbar(shown['x_mean'], shown['ratio_mean'], yerr=shown['ratio_sem'],
                 linestyle='', marker='o', markersize=5, color='tab:blue',
                 elinewidth=1, label=r'$I(Q)/\sqrt{Q}$')

    ax1.set_xscale('log')
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(*ylim)
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(r'$\frac{I(Q)}{\sigma_D \sqrt{Q/V_D}}$')
    ax1.grid(True, which='major', alpha=0.2)

    ax2.set_ylim(0, hist_values.max() * 1.12)
    ax2.set_ylabel(hist_label)
    ax2.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

    n_out = int(((shown['ratio_mean'] < ylim[0]) | (shown['ratio_mean'] > ylim[1])).sum())
    if n_out:
        print(f'[{column}] {n_out} punti fuori da ylim={ylim}')

    #h1, l1 = ax1.get_legend_handles_labels()
    #h2, l2 = ax2.get_legend_handles_labels()
    #ax1.legend(h1 + h2, l1 + l2, loc='upper left')

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Grafico salvato in: {save_path}')


# ==========================================
# MAIN
# ==========================================
if __name__ == '__main__':
    conf = build_conf()
    conf = 's_pfmixlam_burst_q0.665_pc0.241_lf0.196_af2.9_1.4'
    dir_path = os.path.join('database', 'meta' + (f'_{model}' if model else ''))
    meta = load_meta(dir_path, 'meta_' + conf, exclude_pi_one=EXCLUDE_PI_ONE)

    suffix = '_nopi1' if EXCLUDE_PI_ONE else ''
    os.makedirs(output_dir, exist_ok=True)
    prefix = (f'{model}_' if model else '') + conf + suffix

    plot_impact_vs_duration(meta, 'DurationMin', 'Duration in minutes',
                            os.path.join(output_dir, f'{prefix}_minutes.png'),
                            xlim=(1e-3, 1e1), ylim=(0.5, 1.0), density=HIST_DENSITY)
    plot_impact_vs_duration(meta, 'TradedVolume', r'Duration in volume time $V_P/V_D$',
                            os.path.join(output_dir, f'{prefix}_volume_time.png'),
                            xlim=(1e-5, 1e-2), ylim=(0.5, 1.0), density=HIST_DENSITY)