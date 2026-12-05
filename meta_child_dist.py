from math import nan
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import powerlaw
import pandas as pd

# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------
BASE_DIR = Path('database')
REAL_SUBDIR = 'meta'
COUNT_THRESHOLD = 2  # Soglia generale sul conteggio: rimuove i valori con frequenza assoluta <= COUNT_THRESHOLD

plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 20,
    'axes.labelsize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 14
})

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_filename(nb_traders: int, kind: str, exponent: float) -> str:
    if nb_traders == 1:
        return "1"
    return f"{nb_traders}_{kind}" if kind == 'uniform' else f"{nb_traders}_{kind}_{exponent}"

def filter_by_count_threshold(data: np.ndarray, count_threshold: int = None) -> np.ndarray:
    """Rimuove i dati i cui valori hanno conteggio (frequenza assoluta) <= count_threshold."""
    thr = COUNT_THRESHOLD if count_threshold is None else count_threshold
    if thr is None or thr < 0 or len(data) == 0:
        return data
    values, counts_abs = np.unique(data, return_counts=True)
    valid_values = values[counts_abs > thr]
    return data[np.isin(data, valid_values)]

def get_pdf_ccdf(data: np.ndarray, density = True):
    """Calcola in modo corretto e rigoroso la PDF (PMF) e la CCDF empirica basandosi sui valori unici (metodo np.unique)."""
    data = data[np.isfinite(data) & (data >= 1)]
    if len(data) == 0:
        return np.array([]), np.array([]), np.array([])
    
    # Calcolo dei valori unici e delle frequenze assolute
    x_vals, counts = np.unique(data, return_counts=True)
    
    # CCDF empirica esatta: P(X >= x)
    ccdf = counts[::-1].cumsum()[::-1] / len(data)
    
    # PDF / PMF discreta esatta
    pdf = counts / len(data) if density else counts.astype(float)
    
    return x_vals, pdf, ccdf

def load_data(results_dir: Path, nb_traders: int = None, kind: str = None, exponent: float = None, stem: str = None, count_threshold: int = None):
    """Carica i dati .npz dato un insieme di parametri o direttamente uno stem."""
    if stem is None:
        stem = build_filename(nb_traders, kind, exponent)
    filepath = results_dir / f"meta_{stem}.csv"

    if not filepath.exists():
        raise FileNotFoundError(f"File non trovato: '{filepath}'")

    df = pd.read_csv(filepath)
    col = 'NbChild' if 'NbChild' in df.columns else df.columns[-1]
    data = filter_by_count_threshold(df[col].values, count_threshold=count_threshold)
    iterations = 1
    print(f"[load] {filepath} | n={len(data):,}")
    return iterations, data

# ---------------------------------------------------------------------------
# Fit e Plot singolo
# ---------------------------------------------------------------------------
def dist_fit(data: np.ndarray, iterations: int, filename: str, show_ccdf: bool = False, count_threshold: int = None) -> None:
    data = filter_by_count_threshold(data, count_threshold=count_threshold)
    print(len(data) / iterations)

    fit = powerlaw.Fit(data, discrete=True)
    tpl, pl, ln = fit.truncated_power_law, fit.power_law, fit.lognormal

    R_tpl_vs_pl, p_tpl_vs_pl = fit.distribution_compare('truncated_power_law', 'power_law')
    R_tpl_vs_ln, p_tpl_vs_ln = fit.distribution_compare('truncated_power_law', 'lognormal')

    print("=" * 55 + "\n  RISULTATI DEL FIT\n" + "=" * 55)
    print(f"\n--- Truncated Power Law:\n  alpha: {tpl.alpha:.4f}\n  Lambda: {tpl.Lambda:.6f}\n  x_min: {tpl.xmin}")
    print(f"\n--- Power Law pura:\n  alpha: {pl.alpha:.4f}\n  x_min: {pl.xmin}")
    print(f"\n--- Lognormal:\n  mu: {ln.mu:.4f}\n  sigma: {ln.sigma:.4f}")
    print(f"\n--- Likelihood Ratio Tests:\n  vs Power Law: R = {R_tpl_vs_pl:+.3f}, p = {p_tpl_vs_pl:.4f}")
    print(f"  vs Lognormal: R = {R_tpl_vs_ln:+.3f}, p = {p_tpl_vs_ln:.4f}\n" + "=" * 55)

    num_cols = 2 if show_ccdf else 1
    fig, axes = plt.subplots(1, num_cols, figsize=(6.5 * num_cols, 5.5))
    if num_cols == 1:
        axes = [axes]
    else:
        fig.subplots_adjust(wspace=0.35)

    models = [
        (fit.truncated_power_law, f'Trunc. PL α={tpl.alpha:.2f}, Λ={tpl.Lambda:.4f}', '-', 2.2),
        (fit.power_law, f'Power Law α={pl.alpha:.2f}', '--', 1.6),
        (fit.lognormal, f'Lognormal μ={ln.mu:.2f} σ={ln.sigma:.2f}', ':', 1.6)
    ]

    plot_targets = [(axes[0], 'PDF', 'plot_pdf')]
    if show_ccdf:
        plot_targets.append((axes[1], 'CCDF', 'plot_ccdf'))

    for ax, title, plot_method in plot_targets:
        ax.tick_params(labelsize=9)
        ax.set_title(title, fontsize=11, pad=10)
        ax.grid(True, lw=0.5, ls='--', alpha=0.6)
        ax.set_xlabel('n')
        ax.set_ylabel('P(n)' if title == 'PDF' else r'P(N $\ge$ n)')

        getattr(fit, plot_method)(lw=0, marker='o', ms=4, label='Dati empirici', ax=ax)
        for model, label, ls, lw in models:
            getattr(model, label, ls, lw in models)
            getattr(model, plot_method)(lw=lw, ls=ls, label=label if title == 'PDF' else label.split()[0], ax=ax)

        ax.axvline(tpl.xmin, color='grey', lw=1, ls=':', alpha=0.5, label=f'x_min = {tpl.xmin}')
        ax.legend(fontsize=7.5, framealpha=0.3)

    Path('images').mkdir(exist_ok=True)
    fig.savefig(f'images/dist_meta_child_{filename}.png', dpi=300)
    plt.show()

# ---------------------------------------------------------------------------
# Plot di tutte le configurazioni
# ---------------------------------------------------------------------------
def plot_all(name: str, configs: list[dict] = None, lmf_init_conf=None, comparison=False, show_ratio=False, x_log=False, show_ccdf: bool = False, count_threshold: int = None) -> None:
    dir_path = BASE_DIR / name
    all_data = {}

    if configs:
        for cfg in configs:
            stem = build_filename(cfg['nb_traders'], cfg['kind'], cfg['exponent'])
            try:
                all_data[stem] = load_data(dir_path, stem=stem, count_threshold=count_threshold)
            except FileNotFoundError as e:
                print(f"[warn] {e}")
    else:
        for f in sorted(dir_path.glob("meta_*.csv")):
            stem = f.stem.replace('meta_', '')
            all_data[stem] = load_data(dir_path, stem=stem, count_threshold=count_threshold)

    colors = plt.cm.tab10.colors
    pdf_dict = {}

    num_plots = 1 + (1 if show_ccdf else 0) + (1 if show_ratio else 0)
    fig, axes = plt.subplots(1, num_plots, figsize=(6 * num_plots, 6))
    if num_plots == 1:
        axes = [axes]

    ax_idx = 0
    ax_pdf = axes[ax_idx]
    ax_idx += 1

    ax_ccdf = None
    if show_ccdf:
        ax_ccdf = axes[ax_idx]
        ax_idx += 1

    ax_ratio = None
    if show_ratio:
        ax_ratio = axes[ax_idx]
        ax_idx += 1

    plot_configs = [(ax_pdf, 'PDF', 'P(n)')]
    if show_ccdf and ax_ccdf is not None:
        plot_configs.append((ax_ccdf, 'CCDF', 'P(N ≥ n)'))
    if show_ratio and ax_ratio is not None:
        plot_configs.append((ax_ratio, 'PDF Ratios', 'Ratio'))

    for ax, title, ylabel in plot_configs:
        if x_log:
            ax.set_xscale('log')
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_yscale('log')
        ax.set_xlabel('n')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, lw=0.5, ls='--', alpha=0.6)

    for i, (stem, (_, data)) in enumerate(all_data.items()):
        kw = dict(ls='', marker='.', color=colors[i % len(colors)], label=f"({stem.replace('_', ' ')})")
        x_vals, counts, ccdf = get_pdf_ccdf(data)

        traders_key = stem.split('_')[0]
        pdf_dict[traders_key] = (x_vals, counts)

        ax_pdf.plot(x_vals, counts, **kw)
        if show_ccdf and ax_ccdf is not None:
            ax_ccdf.plot(x_vals, ccdf, **kw)

    if show_ratio and ax_ratio is not None:
        ratios_to_compute = [('1', '4'), ('1', '20'), ('4', '20')]
        ratio_colors = ['purple', 'orange', 'green']

        for (num_key, den_key), r_color in zip(ratios_to_compute, ratio_colors):
            if num_key in pdf_dict and den_key in pdf_dict:
                x_num, pdf_num = pdf_dict[num_key]
                x_den, pdf_den = pdf_dict[den_key]

                common_x = np.intersect1d(x_num, x_den)
                val_num = pdf_num[np.isin(x_num, common_x)]
                val_den = pdf_den[np.isin(x_den, common_x)]

                valid_mask = val_den > 0
                ax_ratio.plot(
                    common_x[valid_mask], val_num[valid_mask] / val_den[valid_mask],
                    ls='', marker='o', ms=4, color=r_color, label=f'PDF({num_key}) / PDF({den_key})'
                )

    if lmf_init_conf and comparison:
        from lmf import simulate_lmf_lambda
        if lmf_init_conf[0] == 'lmf':
            alpha, n = lmf_init_conf[1], lmf_init_conf[2]
            dist = (np.random.pareto(alpha, size=10_000_000) + 1).astype(int)
            lmf_label = f"LMF (α={alpha}, N={n})"
        elif lmf_init_conf[0] == 'lmf_lambda':
            alpha, lam = lmf_init_conf[1], lmf_init_conf[2]
            _, _, storico = simulate_lmf_lambda(alpha, lam, total_steps=10_000_000)
            dist = np.array([m['lunghezza_iniziale'] for m in storico])
            lmf_label = f"LMF λ (α={alpha}, λ={lam})"

        if 'dist' in locals() and len(dist) > 0:
            dist = filter_by_count_threshold(dist, count_threshold=count_threshold)
            x_v, cnts, ccdf_l = get_pdf_ccdf(dist)
            kw_lmf = dict(ls='', marker='.', lw=1.5, color='black', label=lmf_label)
            ax_pdf.plot(x_v, cnts, **kw_lmf)
            if show_ccdf and ax_ccdf is not None:
                ax_ccdf.plot(x_v, ccdf_l, **kw_lmf)

    ax_pdf.legend(title="Configurations", title_fontsize=14)

    plt.tight_layout()
    output_dir = Path(f'images/meta_child_dist')
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f'{name}{"_log" if x_log else ""}.png', dpi=300)
    plt.close()

# ---------------------------------------------------------------------------
# Griglia di confronto tra dati reali e simulazioni (su un'unica riga)
# ---------------------------------------------------------------------------
def compare_all_distributions(base_dir: Path, real_config_list: list[dict] = None, sim_config_list: list[dict] = None, image_name: str = "compare_real_vs_simulated_custom", x_log=False, show_ccdf: bool = False, count_threshold: int = None) -> None:
    """
    Confronto basato su liste di configurazioni esplicite, plottate tutte insieme su un'unica riga di grafici (PDF e CCDF).
    """
    if not real_config_list and not sim_config_list:
        print("[compare] Liste di configurazioni reali o simulate non fornite.")
        return

    # Variabile interna per definire la soglia di rumore: esclude gli n con frequenza assoluta <= a questo valore (es. 1 o 2 valori)
    noise_threshold = COUNT_THRESHOLD if count_threshold is None else count_threshold

    def _load_from_configs(config_list):
        loaded = {}
        if not config_list:
            return loaded
        for cfg in config_list:
            subfolder = cfg['folder']
            stem = cfg['stem']  # Prende direttamente lo stem dalla configurazione
            # Estrae la label dalla configurazione se fornita, altrimenti usa il nome della cartella formattato
            label = cfg.get('label', subfolder.replace('meta_', '').replace('_', ' ').strip())
            f_path = base_dir / subfolder / f"meta_{stem}.csv"
            if f_path.exists():
                try:
                    df = pd.read_csv(f_path)
                    col = 'NbChild' if 'NbChild' in df.columns else df.columns[-1]
                    raw_data = df[col].values
                    
                    # Filtra via il rumore: rimuove i valori di n la cui frequenza assoluta è <= noise_threshold
                    filtered_data = filter_by_count_threshold(raw_data, count_threshold=noise_threshold)
                    
                    # Salviamo associando subfolder, stem e la label specifica con i dati filtrati
                    loaded[(subfolder, stem, label)] = filtered_data
                except Exception as e:
                    print(f"[warn] Errore lettura {f_path}: {e}")
            else:
                print(f"[warn] File non trovato: {f_path}")
        return loaded

    real_data = _load_from_configs(real_config_list) if real_config_list else {}
    sim_data = _load_from_configs(sim_config_list) if sim_config_list else {}

    all_loaded_items = list(real_data.items()) + list(sim_data.items())
    if not all_loaded_items:
        print("[compare] Nessun dataset corrispondente trovato.")
        return

    colors = plt.cm.tab10.colors
    
    # Creazione di un'unica riga di subplot (PDF e opzionalmente CCDF) per tutti i dataset
    num_cols = 2 if show_ccdf else 1
    fig, axes = plt.subplots(1, num_cols, figsize=(6.5 * num_cols, 5.5), squeeze=False)
    ax_pdf = axes[0, 0]
    ax_ccdf = axes[0, 1] if show_ccdf else None

    plot_targets = [(ax_pdf, 'PDF', 'P(n)')]
    if show_ccdf and ax_ccdf is not None:
        plot_targets.append((ax_ccdf, 'CCDF', r'P(N $\geq$ n)'))

    for ax, title, ylabel in plot_targets:
        if x_log:
            ax.set_xscale('log')
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_yscale('log')
        ax.set_xlabel('n')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=12, pad=8)
        ax.grid(True, lw=0.4, ls='--', alpha=0.6)

    # Plot di tutti i dataset caricati (reali e simulati) sullo stesso asse con label pulita e marker uniforme
    for i, ((subfolder, stem, label), data_vals) in enumerate(all_loaded_items):
        x_p, cnt_p, ccdf_p = get_pdf_ccdf(data_vals)
        
        # Assegnazione dello stile: nero per i dati reali, colori ciclici per le simulazioni
        if 'real' in label.lower() or subfolder == REAL_SUBDIR:
            color = 'black'
        else:
            color = colors[i % len(colors)]

        # Utilizziamo un marker fisso ('o') e la label esatta senza aggiungere lo stem
        style = dict(ls='', marker='o', ms=3.5, color=color, alpha=1.0, label=label[:1].upper() + label[1:])
        ax_pdf.plot(x_p, cnt_p, **style)
        if show_ccdf and ax_ccdf is not None:
            ax_ccdf.plot(x_p, ccdf_p, **style)

    ax_pdf.legend(fontsize=8, framealpha=0.4, loc='upper right')
    if show_ccdf and ax_ccdf is not None:
        ax_ccdf.legend(fontsize=8, framealpha=0.4, loc='upper right')

    out_path = Path(f'images/meta_child_dist/{image_name}.png')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"[save] {out_path}")
    plt.show()

def plot_trader_distributions(configuration: str, min_orders_per_trader: int = 10, x_log: bool = True, data_model = '', show_ccdf: bool = False, count_threshold: int = None) -> None:
    """
    Legge il file database/meta/meta_{configuration}.csv e calcola la distribuzione
    della dimensione degli ordini (NbChild) separatamente per ciascun trader.
    """
    meta_dir = 'meta'
    if data_model != '':
        meta_dir = meta_dir + '_' + data_model
    
    csv_path = Path("database") / meta_dir / f"meta_{configuration}.csv"
    
    if not csv_path.exists():
        raise FileNotFoundError(f"File CSV non trovato: '{csv_path}'")
        
    # Caricamento dei soli campi utili per ottimizzare la memoria
    df = pd.read_csv(csv_path)
    if 'trader' not in df.columns or 'NbChild' not in df.columns:
        if len(df.columns) >= 2:
            df.columns = ['trader', 'NbChild'] + list(df.columns[2:])
        else:
            raise ValueError(f"Il file {csv_path} non ha colonne valide.")
    
    # Raggruppamento per trader
    grouped = df.groupby('trader')
    
    num_cols = 2 if show_ccdf else 1
    fig, axes = plt.subplots(1, num_cols, figsize=(6.5 * num_cols, 6))
    if num_cols == 1:
        axes = [axes]
    ax_pdf = axes[0]
    ax_ccdf = axes[1] if show_ccdf else None
    
    colors = plt.cm.tab20.colors
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
    
    for i, (trader_id, group) in enumerate(grouped):
        nb_child_data = group['NbChild'].values
        
        # Filtro per trader con un numero sufficiente di dati
        if len(nb_child_data) < min_orders_per_trader:
            continue

        nb_child_data = filter_by_count_threshold(nb_child_data, count_threshold=count_threshold)
        if len(nb_child_data) == 0:
            continue
            
        x_vals, counts, ccdf = get_pdf_ccdf(nb_child_data)

        kw = dict(
            ls='', 
            marker=markers[i % len(markers)], 
            ms=4, 
            color=colors[i % len(colors)], 
            alpha=0.8,
            label=f'{trader_id}'
        )
        
        ax_pdf.plot(x_vals, counts, **kw)
        if show_ccdf and ax_ccdf is not None:
            ax_ccdf.plot(x_vals, ccdf, **kw)

    plot_targets = [(ax_pdf, 'PDF', 'P(n)')]
    if show_ccdf and ax_ccdf is not None:
        plot_targets.append((ax_ccdf, 'CCDF', 'P(N ≥ n)'))

    for ax, title, ylabel in plot_targets:
        if x_log:
            ax.set_xscale('log')
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_yscale('log')
        ax.set_xlabel('n')
        ax.set_ylabel(ylabel)
        #ax.set_title(f'{title} - Traders in Config: {configuration}')
        ax.grid(True, lw=0.5, ls='--', alpha=0.6)
        #ax.legend(fontsize=8, framealpha=0.4, loc='best')

    plt.tight_layout()
    
    output_dir = Path('images/meta_child_dist')
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{f'{data_model}_' if data_model != '' else ''}traders_{configuration}{'_log' if x_log else ''}.png"
    
    fig.savefig(out_path, dpi=300)
    print(f"[save] Grafico salvato in: {out_path}")
    plt.close()

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == '__main__':

    my_configs = [
        {'nb_traders': 1, 'kind': 'uniform', 'exponent': 0.0},
        {'nb_traders': 4, 'kind': 'uniform', 'exponent': 0.0},
        {'nb_traders': 4, 'kind': 'power', 'exponent': 2.0},
        {'nb_traders': 20, 'kind': 'uniform', 'exponent': 0.0},
        {'nb_traders': 20, 'kind': 'power', 'exponent': 2.0},
        {'nb_traders': 20, 'kind': 'power', 'exponent': 4.0}
    ]

    plot_all('meta', configs=my_configs)
    plot_all('meta', configs=my_configs, x_log=True)

    my_configs = [
        {'nb_traders': 1, 'kind': 'uniform', 'exponent': 0.0},
        {'nb_traders': 20, 'kind': 'uniform', 'exponent': 0.0},
        {'nb_traders': 20, 'kind': 'power', 'exponent': 2.0}
    ]

    # Configurazione esplicita con specifica delle cartelle, dello stem e delle label personalizzate per il confronto
    real_configs_to_compare = [
        {'folder': 'meta', 'stem': '20_power_2.0', 'label': 'real'},
    ]

    sim_configs_to_compare = [
        {'folder': 'meta_lmf_n_emp_tim_param_0.3', 'stem': '20_power_2.0', 'label': r'LMF $N$-fixed'},
        {'folder': 'meta_lmf_emp_tim_param_0.3', 'stem': '20_power_2.0', 'label': r'LMF $\lambda$'},
        {'folder': 'meta_lmf_mix_n_emp_tim_param_0.3', 'stem': '20_power_2.0', 'label': 'LMF mix, N = 1'},
        #{'folder': 'meta_nn', 'stem': '20_power_2.0', 'label': 'NN'},
        {'folder': 'meta_tim_param_0.3', 'stem': '20_power_2.0', 'label': 'Volumes AR'},
        {'folder': 'meta_gaussian_emp_tim_param_0.3', 'stem': '20_power_2.0', 'label': 'Gaussian'},
    ]

    # Esecuzione della comparazione su griglia passando le liste esplicite, specificando lo stem nei config e un image_name personalizzato
    compare_all_distributions(
        BASE_DIR, 
        real_config_list=real_configs_to_compare, 
        sim_config_list=sim_configs_to_compare, 
        image_name='compare_20_power_2.0', 
        x_log=False
    )

    real_configs_to_compare = [
    ]

    sim_configs_to_compare = [
        {'folder': 'meta_lmf_emp_tim_param_0.3', 'stem': 'lmf', 'label': 'LMF'},
        {'folder': 'meta_lmf_emp_tim_param_0.3', 'stem': 's_mcmc_K1000_1.5_L10', 'label': 'LMF inverted 1000'},
    ]
    """
    compare_all_distributions(
        BASE_DIR, 
        real_config_list=real_configs_to_compare, 
        sim_config_list=sim_configs_to_compare, 
        image_name='compare_lmf_inversion', 
        x_log=True
    )
    """
    
    # Esegui l'analisi per singolo trader
    config_scelta = "20_uniform"
    data_model = ''
    plot_trader_distributions(config_scelta, min_orders_per_trader=20, data_model=data_model)
    plot_trader_distributions(config_scelta, min_orders_per_trader=20, x_log=False, data_model=data_model)

    config_scelta = "20_power_2.0"
    data_model = ''
    plot_trader_distributions(config_scelta, min_orders_per_trader=20, data_model=data_model)
    plot_trader_distributions(config_scelta, min_orders_per_trader=20, x_log=False, data_model=data_model)