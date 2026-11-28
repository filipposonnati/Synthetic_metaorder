import gc
import os
import re
from os import listdir

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from tqdm import tqdm


def post_impact_model(x, a, beta):
    return a * (x**(1 - beta) - (x - 1)**(1 - beta))


def der_post_impact(x, a, beta):
    return a * (1 - beta) * (x**(-beta) - (x - 1)**(-beta))


def save_transactions(index_time, output_dir='post_transaction_trades'):
    """
    Extract child-order impact data in the *transaction-count* window
    [index_time, index_time + 1] * meta_duration_transactions after the
    start of the meta-order, expressed in volume-time units.

    NOTE: `metaid` is preserved in the output CSV so downstream analysis
    can cluster errors by meta-order (avoiding pseudoreplication when
    multiple trades fall inside the same meta-order window).
    """
    paths = np.array(listdir(os.path.join('database', 'trades_20_power_2.0')))

    meta_cols = [
        'BeginTransactionTime', 'EndTransactionTime',
        'sign', 'MetaVolume', 'metaid', 'trader', 'NbChild', 'BeginMid',
    ]
    meta_dtypes = {
        'BeginTransactionTime': 'float64',
        'EndTransactionTime':   'float64',
        'sign':                 'int8',
        'MetaVolume':           'float32',
        'NbChild':              'int32',
        'BeginMid':             'float32',
    }

    trades_cols = ['TransactionTime', 'BeginMid']
    trades_dtypes = {
        'TransactionTime': 'float64',
        'BeginMid':         'float32',
    }

    out_dir = os.path.join('database', output_dir)
    os.makedirs(out_dir, exist_ok=True)
    file_path = os.path.join(out_dir, f'20_power_2.0_{index_time}.csv')
    file_exists = os.path.isfile(file_path)

    total_rows_written = 0
    empty_meta_files   = 0
    no_overlap_windows = 0

    for path in tqdm(paths, desc=f'save_transactions[{index_time}]', unit='file'):
        trades = pd.read_csv(
            os.path.join('database', 'trades_20_power_2.0', path),
            sep=',',
            usecols=trades_cols,
            dtype=trades_dtypes,
        )
        trades = trades.dropna(subset=['TransactionTime', 'BeginMid'])

        meta = pd.read_csv(
            os.path.join('database', 'meta_20_power_2.0', f'meta{path[6:]}'),
            sep=',',
            usecols=meta_cols,
            dtype=meta_dtypes,
        )
        meta = meta.dropna(subset=['BeginTransactionTime', 'EndTransactionTime'])

        if meta.empty:
            empty_meta_files += 1
            del trades, meta
            continue

        trades = trades.sort_values('TransactionTime')
        trans_time = trades['TransactionTime'].to_numpy()
        begin_mid  = trades['BeginMid'].to_numpy()
        del trades

        rows_out = []

        for meta_row in meta.itertuples(index=False):
            t_begin_meta  = meta_row.BeginTransactionTime
            t_end_meta    = meta_row.EndTransactionTime
            meta_duration = t_end_meta - t_begin_meta
            if meta_duration <= 0:
                continue

            meta_sign     = meta_row.sign
            meta_volume   = meta_row.MetaVolume
            meta_nbchild  = meta_row.NbChild
            meta_beginmid = meta_row.BeginMid
            meta_id       = meta_row.metaid

            t_start_window = t_begin_meta + meta_duration * index_time
            t_end_window   = t_begin_meta + meta_duration * (index_time + 1)

            lo = np.searchsorted(trans_time, t_start_window, side='left')
            hi = np.searchsorted(trans_time, t_end_window,   side='left')
            if hi <= lo:
                no_overlap_windows += 1
                continue

            sel_time = trans_time[lo:hi]
            sel_mid  = begin_mid[lo:hi]

            impact          = (sel_mid - meta_beginmid) * meta_sign
            normalized_time = (sel_time - t_begin_meta) / meta_duration

            rows_out.append(pd.DataFrame({
                'metaid':          meta_id,
                'NormalizedTime':  normalized_time,
                'Impact':          impact,
                'MetaVolume':      meta_volume,
                'TransactionTime': sel_time,
                'NbChild':         meta_nbchild,
            }))

        if rows_out:
            out_df = pd.concat(rows_out, ignore_index=True)
            total_rows_written += len(out_df)
            out_df.to_csv(file_path, mode='a', index=False, header=not file_exists)
            file_exists = True
            del out_df

        del meta, rows_out, trans_time, begin_mid
        gc.collect()

    print(
        f'[save_transactions index_time={index_time}] '
        f'rows written: {total_rows_written}, '
        f'meta files with no usable rows: {empty_meta_files}, '
        f'meta windows with no matching trades: {no_overlap_windows}'
    )


def estimate_Y_in_time_bin(group, bins_vol, power_exp=0.5, min_count_per_vol_bin=3,
                           hist_rel_threshold=0.5, n_boot=500, rng=None):
    """
    Estimate Y = E[I / Q^power_exp] and a robust uncertainty in a single time bin.

    Improvements over naive inverse-variance weighting:
    1. If `metaid` is available, first average observations within each
       (metaid, vol_bin) so correlated trades from the same meta-order do not
       artificially inflate N and shrink std / sqrt(N).
    2. Compute the inverse-variance weighted mean Y_ivw, AND rescale its standard
       error by sqrt(max(1, chi2_red)) (Birge ratio) to account for excess
       dispersion across volume bins.
    3. Also compute a non-parametric bootstrap error across meta-orders (or rows)
       and take the conservative envelope max(Y_err_birge, Y_err_boot) so single
       low-variance bins cannot produce unrealistically tiny error bars.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    group = group.copy()
    group['vol_bin'] = pd.cut(group['MetaVolume'], bins=bins_vol, include_lowest=True)

    # Collapse multiple trades belonging to the same meta-order within each volume bin
    if 'metaid' in group.columns:
        unit_df = (
            group.dropna(subset=['vol_bin'])
            .groupby(['vol_bin', 'metaid'], observed=True, as_index=False)
            .agg(
                MetaVolume=('MetaVolume', 'mean'),
                Impact=('Impact', 'mean'),
            )
        )
    else:
        unit_df = group.dropna(subset=['vol_bin'])[['vol_bin', 'MetaVolume', 'Impact']].copy()

    vol_grouped = unit_df.groupby('vol_bin', observed=True).agg(
        Q_mean=('MetaVolume', 'mean'),
        I_mean=('Impact',     'mean'),
        I_std =('Impact',     'std'),
        count =('Impact',     'count'),
    ).dropna()

    vol_grouped = vol_grouped[vol_grouped['count'] >= min_count_per_vol_bin]
    if len(vol_grouped) < 3:
        return None

    Q     = vol_grouped['Q_mean'].to_numpy()
    I     = vol_grouped['I_mean'].to_numpy()
    I_err = vol_grouped['I_std'].to_numpy() / np.sqrt(vol_grouped['count'].to_numpy())

    # Guard against zero or near-zero standard errors
    valid_err = np.isfinite(I_err) & (I_err > 0)
    if np.sum(valid_err) < 3:
        return None
    Q, I, I_err = Q[valid_err], I[valid_err], I_err[valid_err]

    # Select high-density volume bins using the same unit sample
    h_counts, _ = np.histogram(unit_df['MetaVolume'], bins=bins_vol)
    # Map each surviving vol_bin back to its histogram count
    bin_codes = vol_grouped.index[valid_err].codes
    sel = h_counts[bin_codes] > (np.max(h_counts) * hist_rel_threshold)
    if np.sum(sel) < 2:
        # Fallback: use all valid volume bins if threshold leaves fewer than 2 bins
        sel = np.ones(len(Q), dtype=bool)

    ratios     = I[sel] / (Q[sel] ** power_exp)
    ratio_errs = I_err[sel] / (Q[sel] ** power_exp)

    weights = 1.0 / (ratio_errs ** 2)
    Y = np.sum(weights * ratios) / np.sum(weights)
    Y_err_naive = np.sqrt(1.0 / np.sum(weights))

    # Birge ratio inflation for overdispersion across volume bins
    dof = len(ratios) - 1
    if dof > 0:
        chi2_red = np.sum(weights * (ratios - Y) ** 2) / dof
        birge_factor = np.sqrt(max(1.0, chi2_red))
    else:
        chi2_red = 1.0
        birge_factor = 1.0
    Y_err_birge = Y_err_naive * birge_factor

    # Cluster bootstrap over meta-orders (or rows) on the selected volume range
    sel_bins = vol_grouped.index[valid_err][sel]
    sub_units = unit_df[unit_df['vol_bin'].isin(sel_bins)].copy()
    sub_units['ratio'] = sub_units['Impact'] / (sub_units['MetaVolume'] ** power_exp)

    if 'metaid' in sub_units.columns and sub_units['metaid'].nunique() >= 5:
        cluster_means = sub_units.groupby('metaid')['ratio'].mean().to_numpy()
    else:
        cluster_means = sub_units['ratio'].to_numpy()

    n_units = len(cluster_means)
    if n_units >= 5 and n_boot > 0:
        boot_idx = rng.integers(0, n_units, size=(n_boot, n_units))
        boot_means = cluster_means[boot_idx].mean(axis=1)
        Y_err_boot = float(np.std(boot_means, ddof=1))
    else:
        Y_err_boot = Y_err_birge

    Y_err = max(Y_err_birge, Y_err_boot)

    # Keep positive-impact points for log-log plotting consistency
    pos_mask = I > 0.0
    plot_data = {
        'Q': Q[pos_mask],
        'ratio': I[pos_mask] / (Q[pos_mask] ** power_exp),
        'ratio_err': I_err[pos_mask] / (Q[pos_mask] ** power_exp),
        'chi2_red': chi2_red,
        'Y_err_naive': Y_err_naive,
        'Y_err_birge': Y_err_birge,
        'Y_err_boot': Y_err_boot,
    }
    return Y, Y_err, plot_data


# ── plotting config ──────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.size':       12,
    'axes.titlesize':  20,
    'axes.labelsize':  16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 14,
})

output_dir    = 'post_transaction_trades'
images_subdir = 'impact_transaction_time_curve'
length        = 3
n_time_bins   = 10
power_exp     = 0.5
min_nb_child  = 5
rng           = np.random.default_rng(42)


def _csv_has_data_rows(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    with open(path, 'r') as f:
        next(f, None)
        return next(f, None) is not None


for index_time in range(length):
    csv_path = os.path.join('database', output_dir, f'20_power_2.0_{index_time}.csv')
    if not _csv_has_data_rows(csv_path):
        if os.path.exists(csv_path):
            os.remove(csv_path)
        save_transactions(index_time, output_dir=output_dir)

# ── per-window: subdivide into fine time bins, estimate Y and Y_err ──────────
Y_values     = []
Y_err_values = []
t_centers    = []
t_err_values = []

paths = sorted(listdir(os.path.join('database', output_dir)))[:length]

for path in tqdm(paths, desc='windows', unit='file'):
    post_trades = pd.read_csv(os.path.join('database', output_dir, path), sep=',')
    post_trades = post_trades[post_trades['NbChild'] >= min_nb_child]
    if post_trades.empty:
        print(f'{path}: no rows left after NbChild >= {min_nb_child} filter, skipping.')
        continue

    match = re.search(r"_(\d+)\.csv$", path)
    index = int(match.group(1))

    t_lo = float(index)
    t_hi = 1.0 + index
    time_bins = np.linspace(t_lo, t_hi, n_time_bins + 1)

    post_trades['time_bin'] = pd.cut(
        post_trades['NormalizedTime'], bins=time_bins, include_lowest=True
    )

    fig_ll, axes_ll = plt.subplots(4, 3, figsize=(18, 20))
    axes_ll = axes_ll.flatten()
    subplot_idx = 0

    time_bin_groups = list(post_trades.groupby('time_bin', observed=True))
    for tb, group in tqdm(time_bin_groups, desc=f'estimating bins [{path}]', unit='bin'):
        if len(group) < 10:
            continue

        t_mid = group['NormalizedTime'].mean()
        t_sem = group['NormalizedTime'].std(ddof=1) / np.sqrt(len(group))

        min_vol = group['MetaVolume'].min()
        max_vol = group['MetaVolume'].max()
        if min_vol <= 0 or min_vol == max_vol:
            continue

        bins_vol = np.logspace(np.log10(min_vol), np.log10(max_vol), 51)
        est = estimate_Y_in_time_bin(
            group, bins_vol, power_exp=power_exp, rng=rng
        )
        if est is None:
            continue

        Y, Y_err, pdata = est

        if subplot_idx < len(axes_ll):
            ax = axes_ll[subplot_idx]
            subplot_idx += 1

            ax.set_title(
                f'$t/T$ in [{tb.left:.3f}, {tb.right:.3f}] '
                f'($\chi^2_\nu={pdata["chi2_red"]:.2f}$)',
                fontsize=11
            )

            ax_hist = ax.twinx()
            ax_hist.hist(group['MetaVolume'], bins=bins_vol, color='steelblue', alpha=0.25,
                         label='Volume freq.')
            ax_hist.set_ylabel('Frequency', fontsize=9)
            ax_hist.tick_params(axis='y', labelsize=8)
            ax_hist.set_xscale('log')
            ax_hist.set_zorder(ax.get_zorder() - 1)
            ax.set_facecolor('none')

            ax.errorbar(pdata['Q'], pdata['ratio'], yerr=pdata['ratio_err'],
                        fmt='o', color='crimson', markersize=5,
                        linewidth=1.2, capsize=3, label='Binned mean', zorder=5)

            ax.axhline(Y, linestyle='--', color='black', linewidth=1.5,
                       label=f'$Y$={Y:.3f}±{Y_err:.3f}', zorder=6)
            ax.axhspan(Y - Y_err, Y + Y_err, color='gray', alpha=0.2, zorder=4)

            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('$Q$')
            ax.set_ylabel(rf'$I_i / Q^{{{power_exp}}}$')
            ax.legend(fontsize=8, loc='upper left')
            ax.grid(True, which='both', ls='--', alpha=0.3)

        t_centers.append(t_mid)
        t_err_values.append(t_sem)
        Y_values.append(Y)
        Y_err_values.append(Y_err)

    for idx in range(subplot_idx, len(axes_ll)):
        axes_ll[idx].set_visible(False)

    plt.tight_layout()
    os.makedirs(os.path.join('images', images_subdir), exist_ok=True)
    plt.savefig(
        os.path.join('images', images_subdir, f'{output_dir}_impact_single_{index}.png'),
        dpi=150, bbox_inches='tight'
    )
    plt.close()

    del post_trades
    gc.collect()

t_centers    = np.array(t_centers)
t_err_values = np.array(t_err_values)
Y_values     = np.array(Y_values)
Y_err_values = np.array(Y_err_values)

print(f'\nTotal points collected: {len(t_centers)}')

# ── restrict to t > 1.0 for the decay fit ────────────────────────────────────
fit_mask  = t_centers > 1.0
t_fit     = t_centers[fit_mask]
t_err_fit = t_err_values[fit_mask]
Y_fit     = Y_values[fit_mask]
Y_err_fit = Y_err_values[fit_mask]

print(f'Points used for decay fit (t > 1.0): {len(t_fit)}')

if len(t_fit) < 3:
    raise SystemExit('Not enough data points (need >= 3) available for the decay fit (t > 1.0).')

# ── IRLS / Effective-Variance Fit (propagating both sigma_Y and sigma_t) ─────
# Initial fit using Y errors only
popt, pcov = curve_fit(
    post_impact_model, t_fit, Y_fit,
    sigma=Y_err_fit, absolute_sigma=True,
    p0=[max(Y_fit[0], 1e-4), 0.5],
    bounds=([0.0, 1e-4], [np.inf, 0.9999]),
    maxfev=10000
)

# Iteratively update effective variance: sigma_eff^2 = sigma_Y^2 + (df/dt * sigma_t)^2
for _ in range(15):
    popt_prev = popt.copy()
    dY_dt = der_post_impact(t_fit, *popt)
    eff_err = np.sqrt(Y_err_fit**2 + (dY_dt * t_err_fit)**2)
    popt, pcov = curve_fit(
        post_impact_model, t_fit, Y_fit,
        sigma=eff_err, absolute_sigma=True,
        p0=popt,
        bounds=([0.0, 1e-4], [np.inf, 0.9999]),
        maxfev=10000
    )
    if np.allclose(popt, popt_prev, rtol=1e-7, atol=1e-9):
        break

a_fit, beta_fit = popt
residuals = Y_fit - post_impact_model(t_fit, *popt)
dof = len(t_fit) - len(popt)
chi2 = np.sum((residuals / eff_err) ** 2)
chi2_red = chi2 / dof

# Inflate parameter covariance by max(1, chi2_red) to avoid overconfident errors
cov_scale = max(1.0, chi2_red)
pcov_scaled = pcov * cov_scale

a_err    = np.sqrt(pcov_scaled[0, 0])
beta_err = np.sqrt(pcov_scaled[1, 1])

# Parametric / residual bootstrap check on final fit parameters
n_fit_boot = 1000
boot_params = []
for _ in range(n_fit_boot):
    idx = rng.integers(0, len(t_fit), size=len(t_fit))
    if len(np.unique(idx)) < 3:
        continue
    try:
        p_b, _ = curve_fit(
            post_impact_model, t_fit[idx], Y_fit[idx],
            sigma=eff_err[idx], absolute_sigma=True,
            p0=popt,
            bounds=([0.0, 1e-4], [np.inf, 0.9999]),
            maxfev=5000
        )
        boot_params.append(p_b)
    except Exception:
        pass

if len(boot_params) >= 50:
    boot_params = np.array(boot_params)
    a_err_boot, beta_err_boot = np.std(boot_params, axis=0, ddof=1)
else:
    a_err_boot, beta_err_boot = np.nan, np.nan

print(
    f'Post-impact fit (chi2_red = {chi2_red:.3f}):\n'
    f'  a    = {a_fit:.4f} ± {a_err:.4f}  (bootstrap std: {a_err_boot:.4f})\n'
    f'  beta = {beta_fit:.4f} ± {beta_err:.4f}  (bootstrap std: {beta_err_boot:.4f})'
)

# ── plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))

x_th = np.linspace(t_fit.min(), t_centers.max(), 300)
y_th = post_impact_model(x_th, a_fit, beta_fit)

# 1-sigma confidence band via error propagation of pcov_scaled
eps = 1e-6
J_a = (post_impact_model(x_th, a_fit + eps, beta_fit) - y_th) / eps
J_b = (post_impact_model(x_th, a_fit, beta_fit + eps) - y_th) / eps
y_th_err = np.sqrt(
    (J_a**2) * pcov_scaled[0, 0]
    + (J_b**2) * pcov_scaled[1, 1]
    + 2 * J_a * J_b * pcov_scaled[0, 1]
)

ax.plot(x_th, y_th, linestyle=':', color='black',
        label=rf'Fit: $a={a_fit:.3f}\pm{a_err:.3f}$, $ eta={beta_fit:.3f}\pm{beta_err:.3f}$ ($\chi^2_u={chi2_red:.2f}$)')
ax.fill_between(x_th, y_th - y_th_err, y_th + y_th_err, color='black', alpha=0.15)

ax.errorbar(t_centers, Y_values, xerr=t_err_values, yerr=Y_err_values,
            linestyle='', marker='o', ms=4, color='C0', label=r'$Y(t/T)$')

ax.set_xlabel(r'$t / T$')
ax.set_ylabel(r'$I / \sqrt{Q}$')
ax.legend()
ax.grid(True, which='both', ls='-')
plt.tight_layout()

os.makedirs(os.path.join('images', images_subdir), exist_ok=True)
plt.savefig(os.path.join('images', images_subdir, f'{output_dir}_impact_time_curve.png'), dpi=300)