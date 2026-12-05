import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy.optimize import curve_fit
from scipy.odr import ODR, Model, RealData

# ==========================================
# STYLING CONFIGURATION
# ==========================================

plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 18,
    'axes.labelsize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11
})

# Linear model for log-log scale fit
def linear_model(log_x, slope, intercept):
    return slope * log_x + intercept

# ==========================================
# OUTPUT & DATA LOADING
# ==========================================
output_dir = os.path.join('images', 'impact_volume_curve')
os.makedirs(output_dir, exist_ok=True)

show_q_dist = False  # Flag to display Q distribution on the right axis

#model = 'lmf_emp_tim_param_0.3'
#model = 'var_1000'
#model = 'tim_0.0_1000'
model = ''
#model = 'iid_gaussian_tim_parametric_0.3_1000'

algorithm = 'maitrier' # 'maitrier' or lmf

dir = 'meta'
if model != "":
    dir = dir + "_" + model

dir_path = os.path.join('database', dir)
nb_traders = 20
kind = 'powernb'
exponent = 2.0
pareto_exp = 1.5

if algorithm == 'maitrier':
    if nb_traders == 1:
        conf = f'{nb_traders}'
    elif kind == 'uniform':
        conf = f'{nb_traders}_{kind}'
    else:
        conf = f'{nb_traders}_{kind}_{exponent}'

if algorithm == 'lmf':
    conf = 'lmf'

if algorithm == 's':
    conf = f's_{nb_traders}_lmf_{pareto_exp}'

conf = 's_pfmixlam_burst_q0.665_pc0.241_lf0.196_af2.9_1.4'

path = 'meta_' + conf

# ==========================================
# DEFINE RANGES & PLOT SETUP
# ==========================================
ranges_config = [
    {'min_val': 1, 'op': '>', 'label': r'$n > 1$', 'marker': 'o', 'color': 'tab:blue'},
    {'min_val': 5,  'op': '>=', 'label': r'$n \geq 5$',  'marker': 's', 'color': 'tab:orange'},
    {'min_val': 10, 'op': '>=', 'label': r'$n \geq 10$', 'marker': '^', 'color': 'tab:green'}
]

fig, ax1 = plt.subplots(figsize=(10, 7))

# Create secondary y-axis (linear scale) if flag is active
ax2 = ax1.twinx() if show_q_dist else None

all_x_min = []
all_x_max = []

# Loop over each range, bin the data, compute log-log fit, and plot
for cfg in ranges_config:
    if os.path.exists(os.path.join(dir_path, path + '_' + str(cfg['min_val']) + '.csv')):
        data_path = os.path.join(dir_path, path + '_' + str(cfg['min_val']) + '.csv')
    else:
        data_path = os.path.join(dir_path, path + '.csv')
        
    synthetic_meta = pd.read_csv(
        data_path,
        sep=',',
        parse_dates=['BeginTime', 'EndTime']
    )

    synthetic_meta = synthetic_meta[synthetic_meta['MetaVolume'] > 0]

    df_res = synthetic_meta[['MetaVolume', 'DailyVolume', 'TradedVolume', 'NbChild', 'MetaImpact']].copy()

    if cfg['op'] == '>':
        df_res = df_res[df_res['NbChild'] > cfg['min_val']]
    else:
        df_res = df_res[df_res['NbChild'] >= cfg['min_val']]

    if df_res.empty:
        continue

    # Global logarithmic binning for the range
    min_vol = df_res['MetaVolume'].min()
    max_vol = df_res['MetaVolume'].max()
    bins = np.logspace(np.log10(min_vol), np.log10(max_vol), 51)

    df_res['bin'] = pd.cut(df_res['MetaVolume'], bins=bins, include_lowest=True)

    # BAR PLOT FOR Q FREQUENCY ON SECONDARY Y-AXIS (LINEAR SCALE)
    if show_q_dist and ax2 is not None:
        counts, bin_edges = np.histogram(df_res['MetaVolume'], bins=bins)
        bin_widths = np.diff(bin_edges)
        
        ax2.bar(
            bin_edges[:-1],
            counts,
            width=bin_widths,
            align='edge',
            color=cfg['color'],
            edgecolor=cfg['color'],
            alpha=0.5,
            label=r'$Q$ Frequency'
        )

    # 1. Aggregate ALL bins
    grouped_all = df_res.groupby('bin', observed=True).agg({
        'MetaVolume': ['mean', 'std', 'count'],
        'MetaImpact': ['mean', 'std']
    }).dropna()

    grouped_all.columns = [
        'MetaVolume_mean', 'MetaVolume_std', 'sample_count',
        'MetaImpact_mean', 'MetaImpact_std'
    ]

    grouped_all = grouped_all[
        (grouped_all['MetaVolume_mean'] > 0) & 
        (grouped_all['MetaImpact_mean'] > 0)
    ]

    if grouped_all.empty:
        continue

    # Extract all binned points for plotting
    x_data_all = grouped_all['MetaVolume_mean'].values
    y_data_all = grouped_all['MetaImpact_mean'].values

    all_x_min.append(np.min(x_data_all))
    all_x_max.append(np.max(x_data_all))

    # Plot ALL binned data points on ax1
    ax1.plot(
        x_data_all,
        y_data_all,
        linestyle='',
        marker=cfg['marker'],
        markersize=5,
        color=cfg['color'],
        label=f"Data {cfg['label']}"
    )

    # 2. Filter for HIGH-FREQUENCY bins only (used exclusively for fitting)
    max_samples = grouped_all['sample_count'].max()
    grouped_high_freq = grouped_all[grouped_all['sample_count'] > 0.5 * max_samples].copy()

    if not grouped_high_freq.empty and len(grouped_high_freq) > 2:
        x_fit_data = grouped_high_freq['MetaVolume_mean'].values
        y_fit_data = grouped_high_freq['MetaImpact_mean'].values

        x_std = grouped_high_freq['MetaVolume_std'].values
        y_std = grouped_high_freq['MetaImpact_std'].values
        counts = grouped_high_freq['sample_count'].values

        x_sem = np.where(counts > 1, x_std / np.sqrt(counts), 1e-8)
        y_sem = np.where(counts > 1, y_std / np.sqrt(counts), 1e-8)

        log_x = np.log10(x_fit_data)
        log_y = np.log10(y_fit_data)

        sigma_log_x = x_sem / (x_fit_data * np.log(10))
        sigma_log_y = y_sem / (y_fit_data * np.log(10))

        sigma_log_x = np.maximum(sigma_log_x, 1e-6)
        sigma_log_y = np.maximum(sigma_log_y, 1e-6)

        # Modello lineare per ODR
        def linear_func(p, x):
            return p[0] * x + p[1]

        model_odr = Model(linear_func)
        # ODR accetta direttamente gli errori su X e su Y
        data = RealData(log_x, log_y, sx=sigma_log_x, sy=sigma_log_y)
        odr = ODR(data, model_odr, beta0=[1.0, 0.0])
        out = odr.run()

        slope, intercept = out.beta
        slope_err, intercept_err = out.sd_beta

        # R^2 coefficient of determination, computed in log-log space
        y_pred = slope * log_x + intercept
        ss_res = np.sum((log_y - y_pred) ** 2)
        ss_tot = np.sum((log_y - np.mean(log_y)) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

        print(f"[{cfg['label']}] Slope: {slope:.4f} ± {slope_err:.4f} | Intercept: {intercept:.4f} ± {intercept_err:.4f} | R2: {r2:.4f}")

        x_fit = np.logspace(np.log10(x_fit_data.min()), np.log10(x_fit_data.max()), 100)
        y_fit = (10**intercept) * (x_fit**slope)

        ax1.plot(
            x_fit,
            y_fit,
            linestyle='--',
            linewidth=1.8,
            color=cfg['color'],
            label=rf"Fit {cfg['label']}: ${slope:.3f} \pm {slope_err:.3f}$" + '\n' + rf"($R^2 = {r2:.4f}$)"
        )

# ==========================================
# THEORETICAL CURVE (Q^0.5)
# ==========================================
if all_x_min and all_x_max:
    global_x_min = min(all_x_min) / 2
    global_x_max = max(all_x_max) * 2
    x_ref = np.logspace(np.log10(global_x_min), np.log10(global_x_max), 100)
    y_ref = x_ref**0.5

    ax1.plot(
        x_ref,
        y_ref,
        linestyle='-',
        color='black',
        linewidth=1.2,
        label=r'$\sqrt{Q}$'
    )

# Formatting (English labels)
ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlabel(r'$Q$')
ax1.set_ylabel(r'$I$', color='black')
ax1.grid(True, which="both", ls="-", alpha=0.2)
ax1.set_xlim([1e-6, 1e-2])
ax1.set_ylim([1e-3, 1e-1])

if show_q_dist and ax2 is not None:
    ax2.set_yscale('linear')  # Linear Y-axis for frequency counts
    ax2.set_ylabel('Frequency', color='black')
    ax2.tick_params(axis='y', labelcolor='black')

# Unified legend for both axes
lines_1, labels_1 = ax1.get_legend_handles_labels()
if show_q_dist and ax2 is not None:
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', bbox_to_anchor=(1.12, 1), frameon=True)
else:
    ax1.legend(lines_1, labels_1, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)

plt.tight_layout()

if model == '':
    filepath = os.path.join(output_dir, conf + f'{"" if len(ranges_config) == 1 else "_comparison"}.png')
else:
    filepath = os.path.join(output_dir, model + '_' + conf + f'{"" if len(ranges_config) == 1 else "_comparison"}.png')

plt.savefig(filepath, bbox_inches='tight')
print(f'Saved single fitted figure to: {filepath}')
plt.show()