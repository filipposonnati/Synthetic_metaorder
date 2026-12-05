import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.ticker as mticker
from scipy.odr import ODR, Model, RealData
import os

# Global Plot Configuration
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 20,
    'axes.labelsize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 14
})

def linear_func(p, x):
    """Modello lineare per ODR (spazio log-log): p = [slope, intercept]."""
    return p[0] * x + p[1]

def robust_power_law_fit(x_fit_data, y_fit_data, x_std, y_std, counts):
    """
    Fit ODR in spazio log-log, identico a impact_volume_curve.py:
    errori su X e Y (SEM propagati in log10), beta0=[1, 0].
    """
    if len(x_fit_data) <= 2:
        return None

    try:
        # Incertezza della media (Standard Error of Mean = std / sqrt(N))
        x_sem = np.where(counts > 1, x_std / np.sqrt(counts), 1e-8)
        y_sem = np.where(counts > 1, y_std / np.sqrt(counts), 1e-8)

        log_x = np.log10(x_fit_data)
        log_y = np.log10(y_fit_data)

        # Incertezza propagata in log10: d(log10(z)) = dz / (z * ln(10))
        sigma_log_x = x_sem / (x_fit_data * np.log(10))
        sigma_log_y = y_sem / (y_fit_data * np.log(10))

        sigma_log_x = np.maximum(sigma_log_x, 1e-6)
        sigma_log_y = np.maximum(sigma_log_y, 1e-6)

        model_odr = Model(linear_func)
        data = RealData(log_x, log_y, sx=sigma_log_x, sy=sigma_log_y)
        out = ODR(data, model_odr, beta0=[1.0, 0.0]).run()

        slope, intercept = out.beta
        slope_err, intercept_err = out.sd_beta

        delta = slope
        delta_err = slope_err

        Y = 10**intercept
        Y_err = np.log(10) * Y * intercept_err

        # R² in spazio log-log sui bin usati per il fit
        resid = log_y - (slope * log_x + intercept)
        ss_res = np.sum(resid ** 2)
        ss_tot = np.sum((log_y - log_y.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

        return Y, delta, Y_err, delta_err, r2
    except Exception:
        return None

def bin_data(df, n_bins=51):
    """Common logic to bin MetaVolume and calculate stats (senza copiare il dataframe)."""
    v_min, v_max = df['MetaVolume'].min(), df['MetaVolume'].max()
    if v_min <= 0 or v_max <= 0 or v_min == v_max:
        return None

    bins = np.logspace(np.log10(v_min), np.log10(v_max), n_bins)

    # I bin vengono calcolati su una Series: nessun df.copy() con colonna aggiuntiva
    bin_idx = pd.cut(df['MetaVolume'], bins=bins, include_lowest=True)

    grouped = df.groupby(bin_idx, observed=True).agg(
        MetaVolume_mean=('MetaVolume', 'mean'),
        MetaVolume_std=('MetaVolume', 'std'),
        sample_count=('MetaVolume', 'count'),
        MetaImpact_mean=('MetaImpact', 'mean'),
        MetaImpact_std=('MetaImpact', 'std'),
    ).dropna()

    # Come in impact_volume_curve.py: solo bin con medie positive (necessario per il log)
    grouped = grouped[(grouped['MetaVolume_mean'] > 0) & (grouped['MetaImpact_mean'] > 0)]

    return grouped, bins

def load_model_data(model, file_name_con_estensione, min_child=2):
    """Load and clean data for a given model ('' means real data)."""
    folder_prefix = f"meta_{model}" if model else "meta"
    if os.path.exists(os.path.join("database", folder_prefix, f"meta_{file_name_con_estensione}_{min_child}")):
        path = os.path.join("database", folder_prefix, f"meta_{file_name_con_estensione}_{min_child}.csv")
    else:
        path = os.path.join("database", folder_prefix, f"meta_{file_name_con_estensione}.csv")
    # Legge solo le colonne necessarie
    data = pd.read_csv(path, usecols=['NbChild', 'MetaVolume', 'MetaImpact'])
    data = data[data['MetaVolume'] > 0]   # come in impact_volume_curve.py
    return data[data['NbChild'] >= min_child]

def model_display_name(model):
    """Human-readable label for a model string."""
    return "Real data" if model == '' else model

def config_display_name(file_name_con_estensione, model):
    """Human-readable label for a (filename, model) pair."""
    model_label = model_display_name(model)
    file_clean = file_name_con_estensione.replace('.csv', '')
    return f"{file_clean} | {model_label}"

def _unpack_config(cfg):
    """Normalizza una configurazione in (filename, model, label).
    label e' opzionale: se manca (None) si usa l'etichetta automatica.
    Formati accettati:
      - dict:  {'filename': ..., 'model': ..., 'label': ...}
      - tupla: (filename, model) oppure (filename, model, label)
    """
    if isinstance(cfg, dict):
        return cfg['filename'], cfg['model'], cfg.get('label')
    if len(cfg) >= 3:
        return cfg[0], cfg[1], cfg[2]
    return cfg[0], cfg[1], None

def process_model(model, file_name_con_estensione, min_child, n_bins, label=None):
    """
    Carica, binna e fitta UNA configurazione. Restituisce solo il record leggero
    (grouped, grouped_fit, fit) oppure None. Il dataframe grezzo vive solo qui
    dentro e viene rilasciato all'uscita dalla funzione.
    Se `label` e' dato, viene usato come etichetta in legenda al posto di quella automatica.
    """
    label_base = label if label else config_display_name(file_name_con_estensione, model)
    try:
        df = load_model_data(model, file_name_con_estensione, min_child)
    except FileNotFoundError:
        print(f"[WARNING] File not found for filename='{file_name_con_estensione}', model='{model}', skipping.")
        return None
    except Exception as e:
        print(f"[WARNING] Could not load filename='{file_name_con_estensione}', model='{model}': {e}, skipping.")
        return None

    res = bin_data(df, n_bins)

    # Istogramma di Q sugli stessi bin (frequenze per la distribuzione), prima di liberare df
    q_counts = None
    if res is not None:
        q_counts, _ = np.histogram(df['MetaVolume'].values, bins=res[1])

    # Libera subito il dataframe grezzo: serve solo il risultato del binning
    del df
    gc.collect()

    if res is None:
        print(f"[WARNING] Binning failed for filename='{file_name_con_estensione}', model='{model}', skipping.")
        return None
    grouped, q_bins = res

    max_samples = grouped['sample_count'].max()
    grouped_high_freq = grouped[grouped['sample_count'] > 0.5 * max_samples].copy()

    if grouped_high_freq.empty or len(grouped_high_freq) <= 2:
        print(f"[{label_base}] Not enough high frequency bins, skipping.")
        return None

    fit = robust_power_law_fit(
        grouped_high_freq['MetaVolume_mean'].values,
        grouped_high_freq['MetaImpact_mean'].values,
        grouped_high_freq['MetaVolume_std'].values,
        grouped_high_freq['MetaImpact_std'].values,
        grouped_high_freq['sample_count'].values
    )

    if fit is None:
        print(f"[{label_base}] Fit failed, skipping.")
        return None

    return dict(
        filename=file_name_con_estensione,
        model=model,
        label=label_base,
        custom_label=bool(label),
        grouped=grouped,
        grouped_fit=grouped_high_freq,
        fit=fit,
        q_counts=q_counts,
        q_bins=q_bins,
    )


def plot_aggregate_comparison(configs, image_name,
                              n_bins=51, vertical_shift=10.0, min_child=2,
                              show_q_dist=False, show_inset=True):
    """show_inset: True = disegna l'inset con lo zoom sui punti/fit, False = nessuno zoom."""
    records = []

    for cfg in configs:
        file_name_con_estensione, model, label = _unpack_config(cfg)
        rec = process_model(model, file_name_con_estensione, min_child, n_bins, label=label)
        if rec is not None:
            records.append(rec)

    if not records:
        print("[ERROR] No models could be fitted; aborting comparison plot.")
        return

    # Sort ascending by delta
    records.sort(key=lambda r: r['fit'][1])
    n = len(records)
    inset_items = []
    palette = cm.tab10(np.linspace(0, 1, max(n, 1)))

    # --- CREAZIONE FIGURA CON SUBPLOTS VERTICALI ---
    if show_q_dist:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 14), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    else:
        fig, ax1 = plt.subplots(figsize=(10, 10))
        ax2 = None

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylabel(r'$I(Q)$ (shifted)' if vertical_shift != 1 else r'$I(Q)$')

    if show_q_dist and ax2 is not None:
        ax2.set_xscale("log")
        ax2.set_yscale("linear")
        ax2.set_ylabel('Frequency')
        ax2.set_xlabel(r'$Q$')
    else:
        ax1.set_xlabel(r'$Q$')

    print(f"\n{'Rank':>5}  {'Config':<38}  {'delta':>7}  {'shift':>8}")
    print("-" * 68)

    for rank, (rec, color) in enumerate(zip(records, palette)):
        shift_exp = n - 1 - rank
        shift = vertical_shift ** shift_exp
        grouped = rec['grouped']
        grouped_fit = rec['grouped_fit']
        Y, delta, Y_err, delta_err, r2 = rec['fit']
        label_base = rec['label']

        # Label custom: usata cosi' com'e'. Label automatica: formattata come prima.
        display = label_base if rec['custom_label'] else label_base.replace('_', ' ').capitalize()

        print(f"{rank:>5}  {label_base:<38}  {delta:>7.3f}  ×{shift:>7.2f}")

        x_line = np.logspace(
            np.log10(grouped_fit['MetaVolume_mean'].min()),
            np.log10(grouped_fit['MetaVolume_mean'].max()), 200
        )
        shift_str = rf" ($\times {vertical_shift:.0f}^{{{shift_exp}}}$)" if shift_exp != 0 and vertical_shift != 1.0 else ""
        fit_label = (rf"{display}: "
                     rf"$\delta={delta:.2f} \pm {delta_err:.2f}$, $R^2={r2:.3f}$" + shift_str)

        ax1.plot(
            grouped['MetaVolume_mean'], grouped['MetaImpact_mean'] * shift,
            marker='o', linestyle='', color=color, alpha=1.0, markersize=5
        )

        # --- DISTRIBUZIONE DI Q NEL PANNELLO INFERIORE (ax2) CON LINEE A GRADINI ---
        if show_q_dist and ax2 is not None and rec['q_counts'] is not None:
            edges = rec['q_bins']
            ax2.step(
                edges[:-1], rec['q_counts'], where='post',
                color=color, linewidth=2.0,
                label=display
            )

        y_line = (Y * shift) * (x_line**(delta))
        ax1.plot(
            x_line, y_line,
            linestyle='--', linewidth=2.0, color=color,
            label=fit_label, solid_capstyle='butt'
        )

        inset_items.append(dict(
            color=color, x_line=x_line, y_line=y_line,
            x_pts=grouped_fit['MetaVolume_mean'].values,
            y_pts=grouped_fit['MetaImpact_mean'].values * shift,
        ))

    print("-" * 68)

    # --- Inset sul grafico principale (ax1) ---
    if show_inset:
        x_lo = min(it['x_line'].min() for it in inset_items)
        x_hi = max(it['x_line'].max() for it in inset_items)
        y_lo = min(min(it['y_line'].min(), it['y_pts'].min()) for it in inset_items)
        y_hi = max(max(it['y_line'].max(), it['y_pts'].max()) for it in inset_items)
        x_lo, x_hi = x_lo / 1.15, x_hi * 1.15
        y_lo, y_hi = y_lo / 1.15, y_hi * 1.15

        axins = ax1.inset_axes([0.52, 0.07, 0.45, 0.35])
        axins.set_xscale("log")
        axins.set_yscale("log")
        for it in inset_items:
            axins.plot(it['x_pts'], it['y_pts'], marker='o', linestyle='',
                       color=it['color'], markersize=4)
            axins.plot(it['x_line'], it['y_line'], linestyle='--', linewidth=1.8,
                       color=it['color'], solid_capstyle='butt')
        axins.set_xlim(x_lo, x_hi)
        axins.set_ylim(y_lo, y_hi)
        for axis in (axins.xaxis, axins.yaxis):
            axis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=20))
            axis.set_major_formatter(mticker.LogFormatterSciNotation(base=10, labelOnlyBase=False))
            axis.set_minor_locator(mticker.NullLocator())
            axis.set_minor_formatter(mticker.NullFormatter())
        axins.tick_params(labelsize=8)
        axins.grid(True, which='both', linewidth=0.6, alpha=0.6)
        axins.set_facecolor('white')
        ax1.indicate_inset_zoom(axins, edgecolor='black', alpha=0.8)

    # --- Legende e Griglie per entrambi i pannelli ---
    handles1, labels1 = ax1.get_legend_handles_labels()
    ax1.legend(handles1, labels1, loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=1)
    ax1.grid(True, which='both', linewidth=1.0, alpha=0.7)

    if show_q_dist and ax2 is not None:
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax2.legend(handles2, labels2, loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=1)
        ax2.grid(True, which='both', linewidth=1.0, alpha=0.7)

    #plt.xlim(1e-6, 1e-2)
    #plt.ylim(2e-3, 3e-2)

    plt.tight_layout()
    plt.savefig(os.path.join('images', f'{image_name}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Comparison plot saved: {os.path.join('images', f'{image_name}.png')}")

    return records

if __name__ == "__main__":
    # Configurazioni: (filename, model, label)  oppure  (filename, model)  oppure
    # {'filename': ..., 'model': ..., 'label': ...}
    # La label e' opzionale: se omessa si usa quella automatica "filename | model".
    configs = [
        #('20_power_2.0.csv', '', 'Real data 20 power 2.0'),
        #('20_power_2.0.csv', 'var_1000', 'var 1000'),
        ('s_lam0.2_hmmL_1.2', '', r'$\lambda=0.2,\ \alpha=1.2$'),
        ('s_lam0.3_hmmL_1.2', '', r'$\lambda=0.3,\ \alpha=1.2$'),
        ('s_lam0.2_hmmL_1.4', '', r'$\lambda=0.2,\ \alpha=1.4$'),
        ('s_lam0.3_hmmL_1.4', '', r'$\lambda=0.3,\ \alpha=1.4$'),
        ('s_3_hmm_1.5', '', r'$N=3,\ \alpha=1.5$'),
    ]

    target_dir = "impact_volume_curve_analysis"
    min_child = 2
    show_q_dist = False
    show_inset = False      # True: inset con lo zoom | False: nessuno zoom

    print("\n" + "="*70)
    print(f"AVVIO ANALISI: {target_dir} (n >= {min_child})")
    print("="*70)

    os.makedirs(os.path.join("images", target_dir), exist_ok=True)

    img_comparison = f"{target_dir}/hmm_lambda_comparison"
    print(f"Grafico di confronto complessivo: images/{img_comparison}.png")
    records = plot_aggregate_comparison(
        configs=configs,
        image_name=img_comparison,
        vertical_shift=1.0,
        min_child=min_child,
        show_q_dist=show_q_dist,
        show_inset=show_inset,
    )