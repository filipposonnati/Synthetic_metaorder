import os
import re
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# CONFIGURAZIONE DEI SET DI DATI
# =============================================================================

@dataclass
class BucciConfig:
    """Descrive un set di dati da plottare in plot_bucci."""
    path: str                          # file csv (meta_*.csv)
    label: str                         # etichetta in legenda
    color: Optional[str] = None        # None -> ciclo colori di matplotlib
    marker: str = '.'                  # marker dei punti binnati
    min_nb_child: int = 1              # tieni solo le righe con NbChild > min_nb_child
    n_bins: int = 101                  # numero di edge dei bin logaritmici
    show_hist: bool = True             # disegna anche l'istogramma del participation rate
    alpha: float = 1.0                 # trasparenza di punti e istogramma


_META_PATTERN = re.compile(
    r"meta_(?:(?P<num_one>1)|(?P<num_others>\d+)_(?P<kind>\w+?)(?:_(?P<exp>[\d.]+))?)\.csv"
)


def label_from_filename(filename):
    """Etichetta automatica dal nome file, con la stessa logica del vecchio plot_bucci."""
    if filename == 'meta_lmf.csv':
        return 'lmf'
    match = _META_PATTERN.search(filename)
    if match is None:
        return os.path.splitext(filename)[0]
    num_traders = match.group('num_one') or match.group('num_others')
    parts = [str(num_traders), match.group('kind') or '', match.group('exp') or '']
    return ' '.join(p for p in parts if p)


def configs_from_dir(directory, skip=('meta_1.csv',), **kwargs):
    """Costruisce una BucciConfig per ogni csv della cartella (comportamento del vecchio
    plot_bucci). I kwargs sono passati a tutte le configurazioni."""
    return [BucciConfig(path=os.path.join(directory, f), label=label_from_filename(f), **kwargs)
            for f in sorted(os.listdir(directory))
            if f.endswith('.csv') and f not in skip]


# =============================================================================
# PLOT
# =============================================================================

def plot_bucci(configurations: Sequence[BucciConfig],
               save_path='images/part_rate/bucci.png',
               xlim=(1e-3, 1.2), ylim=(2e-1, 1e1), show=False,
               diagnose=True, diagnose_rows=12, show_hidden=True):
    """
    Per ogni configurazione: curva I(Q)/sqrt(Q) in funzione del participation rate
    pi = Q/Q_P (pannello alto) e istogramma di pi (pannello basso).

    diagnose    : stampa, per ogni set, i bin non disegnati (media, errore, n campioni)
    show_hidden : segna con una 'x' sul bordo inferiore i bin con media <= ylim[0]
                  (media negativa o sotto l'asse), cosi' si vede che esistono
    """
    if not configurations:
        raise ValueError('configurations is empty')

    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 18,
        'axes.labelsize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 11
    })

    fig, (ax_main, ax_hist) = plt.subplots(
        2, 1, figsize=(8, 10), sharex=True, gridspec_kw={'hspace': 0.08}
    )
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for i, cfg in enumerate(configurations):
        color = cfg.color or color_cycle[i % len(color_cycle)]

        meta = pd.read_csv(cfg.path, sep=',', parse_dates=['BeginTime', 'EndTime'])
        meta['NbChild'] = pd.to_numeric(meta['NbChild'], errors='coerce')
        df_res = meta[['MetaVolume', 'MetaImpact', 'TradedVolume', 'NbChild']].copy()
        df_res = df_res[df_res['NbChild'] > cfg.min_nb_child].drop(columns=['NbChild'])

        df_res['Ratio'] = df_res['MetaImpact'] / np.sqrt(df_res['MetaVolume'])
        df_res['ParticipationRate'] = df_res['MetaVolume'] / df_res['TradedVolume']
        #df_res = df_res.replace([np.inf, -np.inf], np.nan).dropna(subset=['Ratio', 'ParticipationRate'])
        df_res = df_res[df_res['ParticipationRate'] > 0]
        if df_res.empty:
            print(f'[plot_bucci] nessun dato valido per "{cfg.label}" ({cfg.path}), saltato')
            continue

        pr = df_res['ParticipationRate'].to_numpy()
        bins = np.logspace(np.log10(pr.min()), np.log10(pr.max()), cfg.n_bins)

        if cfg.show_hist:
            counts, edges = np.histogram(pr, bins=bins)
            ax_hist.step(np.append(edges[:-1], edges[-1]), np.append(counts, 0),
                         where='post', color=color, alpha=cfg.alpha, linewidth=1.5,
                         label=cfg.label)

        df_res['bin'] = pd.cut(df_res['ParticipationRate'], bins=bins, include_lowest=True)
        grouped = df_res.groupby('bin', observed=True).agg({
            'ParticipationRate': ['mean', 'std'],
            'Ratio': ['mean', 'std', 'count'],
            'MetaImpact': ['mean'],
            'MetaVolume': ['mean']
        })

        grouped = grouped.dropna(subset=[('ParticipationRate', 'mean'), ('Ratio', 'mean')])

        grouped.columns = ['PR_mean', 'PR_std', 'Ratio_mean', 'Ratio_std', 'sample_count',
                           'I_mean', 'Q_mean']

        sqrt_n = np.sqrt(grouped['sample_count'].to_numpy())
        grouped['Ratio_sem'] = grouped['Ratio_std'].fillna(0.0).to_numpy() / sqrt_n
        grouped['PR_sem'] = grouped['PR_std'].fillna(0.0).to_numpy() / sqrt_n

        # Un punto e' visibile solo se la media e' sopra il limite inferiore dell'asse log:
        # medie <= 0 (o < ylim[0]) non si possono disegnare, ma il bin esiste.
        visible = grouped['Ratio_mean'] > ylim[0]
        hidden = grouped[~visible]

        if diagnose:
            n_neg = int((hidden['Ratio_mean'] <= 0).sum())
            print(f'[{cfg.label}] bin non vuoti: {len(grouped)} | non visibili: {len(hidden)} '
                  f'(media<=0: {n_neg}, 0<media<={ylim[0]:g}: {len(hidden) - n_neg}) | '
                  f'campioni nei bin non visibili: {int(hidden["sample_count"].sum())}')
            if len(hidden):
                h = hidden.copy()
                h['mean/sem'] = h['Ratio_mean'] / h['Ratio_sem'].replace(0, np.nan)
                # I_mean, Q_mean: se I_mean e' ~costante al variare di Q_mean il contributo negativo
                # e' un offset indipendente da Q; se scala come sqrt(Q) e' un impatto negativo.
                cols = ['PR_mean', 'Ratio_mean', 'Ratio_sem', 'mean/sem', 'I_mean', 'Q_mean',
                        'sample_count']
                # prima i bin con piu' campioni (sono i piu' informativi), poi per PR crescente
                top = h.sort_values('sample_count', ascending=False).head(diagnose_rows)
                print(top[cols].sort_values('PR_mean').to_string(
                    index=False, float_format=lambda v: f'{v:.3e}'))

        vis = grouped[visible]
        ax_main.errorbar(vis['PR_mean'].to_numpy(), vis['Ratio_mean'].to_numpy(),
                         yerr=[np.minimum(vis['Ratio_sem'], 0.99 * vis['Ratio_mean']).to_numpy(),
                               vis['Ratio_sem'].to_numpy()],
                         xerr=vis['PR_sem'].to_numpy(),
                         linestyle='', marker=cfg.marker, color=color, alpha=cfg.alpha,
                         label=cfg.label)

        if show_hidden and len(hidden):
            ax_main.plot(hidden['PR_mean'].to_numpy(),
                         np.full(len(hidden), ylim[0] * 1.6),
                         linestyle='', marker='x', markersize=4, color=color,
                         alpha=0.6 * cfg.alpha)

    ax_main.set_xscale('log')
    ax_main.set_yscale('log')
    ax_main.set_xlim(*xlim)
    ax_main.set_ylim(*ylim)
    ax_main.set_ylabel(r'$I(Q) / \sqrt{Q}$')
    ax_main.grid(True, which='both', ls='-')
    ax_main.legend(loc='upper left', bbox_to_anchor=(1.01, 0.99), borderaxespad=0)
    plt.setp(ax_main.get_xticklabels(), visible=False)

    ax_hist.set_xscale('log')
    ax_hist.set_xlim(xlim[0], max(xlim[1], 1.0))
    ax_hist.set_xlabel(r'$\pi = Q / Q_P$')
    ax_hist.set_ylabel('Count')
    ax_hist.grid(True, which='both', ls='-')

    plt.subplots_adjust(left=0.1, right=0.95, top=0.95, bottom=0.1)
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    if show:
        plt.show()
    plt.close()
    print(f'Grafico salvato in: {save_path}')


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    # Opzione 1: tutti i csv di una cartella, etichette ricavate dal nome file (equivalente al vecchio plot_bucci(model)).
    """
    model = ''   # es. 'lmf_emp_tim_param_0.3'
    directory = os.path.join('database', 'meta' if model == '' else f'meta_{model}')
    configurations = configs_from_dir(directory)

    # Opzione 2: elenco esplicito, anche da cartelle diverse e con opzioni per set.
    configurations = [
        BucciConfig(path='database/meta/meta_20_power_2.0.csv', label='maitrier 20 power 2.0'),
        BucciConfig(path='database/meta/meta_lmf.csv', label='lmf', color='black', marker='s'),
        BucciConfig(path='database/meta_tim_0.0/meta_20_uniform.csv', label='tim 0.0', min_nb_child=2, show_hist=False),
    ]

    save_name = 'real_data' if model == '' else f'{model}'
    plot_bucci(configurations, save_path=os.path.join('images', 'bucci', 'singular_model', f'{save_name}.png'))
    """

    """
    configurations = [
        BucciConfig(path='database/meta/meta_20_power_2.0.csv', label='Real data (20 power 2.0)'),
        BucciConfig(path='database/meta/meta_10_power_2.0.csv', label='Real data (10 power 2.0)'),
        BucciConfig(path='database/meta/meta_4_power_2.0.csv', label='Real data (4 power 2.0)'),
        BucciConfig(path='database/meta/meta_20_uniform.csv', label='Real data (20 uniform)', marker='.'),
        BucciConfig(path='database/meta/meta_10_uniform.csv', label='Real data (10 uniform)', marker='.'),
        BucciConfig(path='database/meta/meta_4_uniform.csv', label='Real data (4 uniform)', marker='.'),
    ]

    plot_bucci(configurations, save_path=os.path.join('images', 'bucci', f'maitrier.png'), show_hidden=False)

    configurations = [
        BucciConfig(path='database/meta/meta_20_power_2.0.csv', label='Real data (20 power 2.0)'),
        BucciConfig(path='database/meta_lmf_emp_tim_param_0.3/meta_20_power_2.0.csv', label='Lmf emp tim param 0.3 (20 power 2.0)'),
        BucciConfig(path='database/meta_lmf_emp_tim_0.0/meta_20_power_2.0.csv', label='Lmf emp tim 0.0 (20 power 2.0)'),
        BucciConfig(path='database/meta/meta_20_uniform.csv', label='Real data (20 uniform)', marker='x'),
        BucciConfig(path='database/meta_lmf_emp_tim_param_0.3/meta_20_uniform.csv', label='Lmf emp tim param 0.3 (20 uniform)', marker='x'),
        BucciConfig(path='database/meta_lmf_emp_tim_0.0/meta_20_uniform.csv', label='Lmf emp tim 0.0 (20 uniform)', marker='x'),
    ]

    plot_bucci(configurations, save_path=os.path.join('images', 'bucci', f'maitrier_comparison.png'))
    """


    """
    configurations = [
        BucciConfig(path='database/meta_lmf_emp_tim_0.0/meta_lmf.csv', label='lmf emp tim 0.0 lmf'),
        BucciConfig(path='database/meta_lmf_emp_tim_0.3/meta_lmf.csv', label='lmf emp tim 0.3 lmf'),
        BucciConfig(path='database/meta_lmf_emp_tim_0.5/meta_lmf.csv', label='lmf emp tim 0.5 lmf'),
        BucciConfig(path='database/meta_lmf_emp_tim_1.0/meta_lmf.csv', label='lmf emp tim 1.0 lmf'),
    ]

    plot_bucci(configurations, save_path=os.path.join('images', 'bucci', f'lmf_emp_tim_lmf.png'))

    configurations = [
        BucciConfig(path='database/meta_lmf_emp_tim_param_0.0/meta_lmf.csv', label='lmf emp tim param 0.0 lmf'),
        BucciConfig(path='database/meta_lmf_emp_tim_param_0.3/meta_lmf.csv', label='lmf emp tim param 0.3 lmf'),
        BucciConfig(path='database/meta_lmf_emp_tim_param_0.5/meta_lmf.csv', label='lmf emp tim param 0.5 lmf'),
        BucciConfig(path='database/meta_lmf_emp_tim_param_1.0/meta_lmf.csv', label='lmf emp tim param 1.0 lmf'),
    ]

    plot_bucci(configurations, save_path=os.path.join('images', 'bucci', f'lmf_emp_tim_param_lmf.png'))
    """

    """
    configurations = [
        BucciConfig(path='database/meta_lmf_emp_tim_param_0.3/meta_s_3_hmm_1.5.csv', label=r'$N = 3, \alpha = 1.5 $'),
        BucciConfig(path='database/meta_lmf_emp_tim_param_0.3/meta_s_2_hmm_1.5.csv', label=r'$N = 2, \alpha = 1.5 $'),
        #BucciConfig(path='database/meta_lmf_emp_tim_param_0.3/meta_s_3_hmmP10_1.5.csv', label = 'inv hmm pareto'),
        BucciConfig(path='database/meta_lmf_emp_tim_param_0.3/meta_s_lam0.2_hmmL_1.5.csv', label=r'$\lambda =  0.2, \alpha = 1.5$'),
        BucciConfig(path='database/meta_lmf_emp_tim_param_0.3/meta_s_lam0.2_hmmL_1.2.csv', label=r'$\lambda =  0.2, \alpha = 1.2$'),
        BucciConfig(path='database/meta_lmf_emp_tim_param_0.3/meta_s_truth.csv', label='LMF meta-orders'),
    ]

    plot_bucci(configurations, save_path=os.path.join('images', 'bucci', f's_hmm_lmf.png'), xlim=(1e-2, 1.2), ylim=(2e-1, 2), show_hidden=False)
    """

    configurations = [
        BucciConfig(path='database/meta/meta_s_3_hmm_1.5.csv', label=r'$N = 3, \alpha = 1.5 $'),
        #BucciConfig(path='database/meta/meta_s_2_hmm_1.5.csv', label=r'$N = 2, \alpha = 1.5 $'),
        #BucciConfig(path='database/meta/meta_s_3_hmmP10_1.5.csv', label='inversion 3 hmm pareto 1.5'),
        BucciConfig(path='database/meta/meta_s_lam0.2_hmmL_1.2.csv', label=r'$\lambda = 0.2, \alpha = 1.2$'),
        BucciConfig(path='database/meta/meta_s_lam0.3_hmmL_1.2.csv', label=r'$\lambda = 0.3, \alpha = 1.2$'),
    ]

    plot_bucci(configurations, save_path=os.path.join('images', 'bucci', f's_hmm.png'), xlim=(1e-2, 1.2), ylim=(4e-1, 2), show_hidden=False)

    configurations = [
            BucciConfig(path='database/meta_lmf_emp_tim_param_0.3/meta_lmf.csv', label=r'LMF'),
            BucciConfig(path='database/meta_lmf_emp_tim_param_0.3/meta_s_mcmc_K1000_1.5_L10.csv', label=r'LMF MCMC Inverted'),
    ]
    
    plot_bucci(configurations, save_path=os.path.join('images', 'bucci', f'lmf_inversion.png'), xlim=(1e-2, 1.2), ylim=(4e-1, 2), show_hidden=False)

    configurations = [
        BucciConfig(path='database/meta/meta_20_power_2.0.csv', label='Maitrier 20 power 2.0', marker = 'x'),
        BucciConfig(path='database/meta/meta_20_uniform.csv', label='Maitrier 20 uniform', marker='x'),
        BucciConfig(path='database/meta/meta_s_lam0.3_hmmL_1.2.csv', label=r'S $\lambda = 0.3, \alpha = 1.2$'),
        BucciConfig(path='database/meta/meta_s_pfmix_burst_q0.76_pc0.24_af2.74_1.5.csv', label=r'S pf'),
    ]

    plot_bucci(configurations, save_path=os.path.join('images', 'bucci', f'comparison.png'), show_hidden=False)