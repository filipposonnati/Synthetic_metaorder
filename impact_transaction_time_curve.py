import gc
import os
import re
from os import listdir

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════════════════
# MODELLI DI FIT PER IL DECADIMENTO (x = t/T > 1)
# ══════════════════════════════════════════════════════════════════════════════

def power_model(x, a, beta):
    """Decadimento a potenza che tende a zero (modello originale)."""
    return a * (x**(1 - beta) - (x - 1)**(1 - beta))


def der_power_model(x, a, beta):
    return a * (1 - beta) * (x**(-beta) - (x - 1)**(-beta))


def power_offset_model(x, a, beta, y_inf):
    """Decadimento a potenza + plateau (impatto permanente Y_inf)."""
    return y_inf + a * (x**(1 - beta) - (x - 1)**(1 - beta))


def der_power_offset_model(x, a, beta, y_inf):
    return a * (1 - beta) * (x**(-beta) - (x - 1)**(-beta))


def exp_offset_model(x, A, tau, y_inf):
    """Rilassamento esponenziale + plateau."""
    return y_inf + A * np.exp(-(x - 1) / tau)


def der_exp_offset_model(x, A, tau, y_inf):
    return -(A / tau) * np.exp(-(x - 1) / tau)


MODELS = {
    'power': dict(
        func=power_model, der=der_power_model,
        names=['a', 'beta'],
        p0=lambda Y: [max(Y[0], 1e-4), 0.5],
        bounds=([0.0, 1e-4], [np.inf, 0.9999]),
        legend=lambda p, e: rf'Power (no offset): $a={p[0]:.3f}\pm{e[0]:.3f}$, $\beta={p[1]:.3f}\pm{e[1]:.3f}$',
        style=dict(linestyle=':', color='gray'),
    ),
    'power_offset': dict(
        func=power_offset_model, der=der_power_offset_model,
        names=['a', 'beta', 'Y_inf'],
        p0=lambda Y: [max(Y[0] - Y[-1], 1e-3), 0.5, max(Y[-1], 1e-4)],
        bounds=([0.0, 1e-4, 0.0], [np.inf, 0.9999, np.inf]),
        legend=lambda p, e: (rf'Power + offset: $Y_\infty={p[2]:.3f}\pm{e[2]:.3f}$, '
                             rf'$a={p[0]:.3f}\pm{e[0]:.3f}$, $\beta={p[1]:.3f}\pm{e[1]:.3f}$'),
        style=dict(linestyle='-', color='black'),
    ),
    'exp_offset': dict(
        func=exp_offset_model, der=der_exp_offset_model,
        names=['A', 'tau', 'Y_inf'],
        p0=lambda Y: [max(Y[0] - Y[-1], 1e-3), 0.5, max(Y[-1], 1e-4)],
        bounds=([0.0, 1e-3, 0.0], [np.inf, np.inf, np.inf]),
        legend=lambda p, e: (rf'Exp + offset: $Y_\infty={p[2]:.3f}\pm{e[2]:.3f}$, '
                             rf'$A={p[0]:.3f}\pm{e[0]:.3f}$, $\tau={p[1]:.3f}\pm{e[1]:.3f}$'),
        style=dict(linestyle='--', color='C3'),
    ),
}


def fit_decay(name, t, Y, Y_err, t_err, rng, n_boot=1000):
    """
    Fit IRLS / effective-variance (propaga sia sigma_Y sia sigma_t) del modello `name`.
    Ritorna un dict con parametri, errori (Birge e bootstrap), chi2, chi2_red, AIC, AICc.
    """
    spec = MODELS[name]
    f, d = spec['func'], spec['der']
    k = len(spec['names'])
    bounds = spec['bounds']

    popt, pcov = curve_fit(
        f, t, Y, sigma=Y_err, absolute_sigma=True,
        p0=spec['p0'](Y), bounds=bounds, maxfev=10000
    )

    eff_err = Y_err
    for _ in range(15):
        popt_prev = popt.copy()
        eff_err = np.sqrt(Y_err**2 + (d(t, *popt) * t_err)**2)
        popt, pcov = curve_fit(
            f, t, Y, sigma=eff_err, absolute_sigma=True,
            p0=popt, bounds=bounds, maxfev=10000
        )
        if np.allclose(popt, popt_prev, rtol=1e-7, atol=1e-9):
            break

    n = len(t)
    dof = n - k
    chi2 = float(np.sum(((Y - f(t, *popt)) / eff_err) ** 2))
    chi2_red = chi2 / dof

    pcov_scaled = pcov * max(1.0, chi2_red)          # Birge ratio
    perr = np.sqrt(np.diag(pcov_scaled))

    boot_params = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(idx)) < k + 1:
            continue
        try:
            p_b, _ = curve_fit(
                f, t[idx], Y[idx], sigma=eff_err[idx], absolute_sigma=True,
                p0=popt, bounds=bounds, maxfev=5000
            )
            boot_params.append(p_b)
        except Exception:
            pass
    if len(boot_params) >= 50:
        perr_boot = np.std(np.array(boot_params), axis=0, ddof=1)
    else:
        perr_boot = np.full(k, np.nan)

    aic = chi2 + 2 * k
    aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.nan

    return dict(name=name, popt=popt, perr=perr, perr_boot=perr_boot, chi2=chi2,
                chi2_red=chi2_red, dof=dof, aic=aic, aicc=aicc, n=n)


def save_transactions(index_time, output_dir='post_transaction_trades', config='20_power_2.0'):
    """
    Extract child-order impact data in the *transaction-count* window
    [index_time, index_time + 1] * meta_duration_transactions after the
    start of the meta-order, expressed in volume-time units.

    NOTE: `metaid` is preserved in the output CSV so downstream analysis
    can cluster errors by meta-order (avoiding pseudoreplication when
    multiple trades fall inside the same meta-order window).
    """
    trades_dir = os.path.join('database', f'trades_{config}')
    meta_dir   = os.path.join('database', f'meta_{config}')
    paths = np.array(sorted(listdir(trades_dir)))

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

    trades_cols = ['BeginTransactionTime', 'BeginMid']
    trades_dtypes = {
        'BeginTransactionTime': 'float64',
        'BeginMid':             'float32',
    }

    out_dir = os.path.join('database', output_dir)
    os.makedirs(out_dir, exist_ok=True)
    file_path = os.path.join(out_dir, f'{config}_{index_time}.csv')
    file_exists = os.path.isfile(file_path)

    total_rows_written = 0
    empty_meta_files   = 0
    no_overlap_windows = 0

    for path in tqdm(paths, desc=f'save_transactions[{index_time}]', unit='file'):
        trades = pd.read_csv(
            os.path.join(trades_dir, path),
            sep=',',
            usecols=trades_cols,
            dtype=trades_dtypes,
        )
        trades = trades.dropna(subset=['BeginTransactionTime', 'BeginMid'])

        meta_name = f'meta{path[6:]}' if path.startswith('trades') else f'meta_{path}'
        meta = pd.read_csv(
            os.path.join(meta_dir, meta_name),
            sep=',',
            usecols=meta_cols,
            dtype=meta_dtypes,
        )
        meta = meta.dropna(subset=['BeginTransactionTime', 'EndTransactionTime'])

        if meta.empty or trades.empty:
            empty_meta_files += int(meta.empty)
            del trades, meta
            continue

        trades = trades.sort_values('BeginTransactionTime')
        trans_time = trades['BeginTransactionTime'].to_numpy()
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

    valid_err = np.isfinite(I_err) & (I_err > 0)
    if np.sum(valid_err) < 3:
        return None
    Q, I, I_err = Q[valid_err], I[valid_err], I_err[valid_err]

    h_counts, _ = np.histogram(unit_df['MetaVolume'], bins=bins_vol)
    bin_codes = vol_grouped.index[valid_err].codes
    sel = h_counts[bin_codes] > (np.max(h_counts) * hist_rel_threshold)
    if np.sum(sel) < 2:
        sel = np.ones(len(Q), dtype=bool)

    ratios     = I[sel] / (Q[sel] ** power_exp)
    ratio_errs = I_err[sel] / (Q[sel] ** power_exp)

    weights = 1.0 / (ratio_errs ** 2)
    Y = np.sum(weights * ratios) / np.sum(weights)
    Y_err_naive = np.sqrt(1.0 / np.sum(weights))

    dof = len(ratios) - 1
    if dof > 0:
        chi2_red = np.sum(weights * (ratios - Y) ** 2) / dof
        birge_factor = np.sqrt(max(1.0, chi2_red))
    else:
        chi2_red = 1.0
        birge_factor = 1.0
    Y_err_birge = Y_err_naive * birge_factor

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

config        = '20_uniform' # configurazione modificabile (es. '20_power_2.0', '50_exp_1.5', ecc.)
output_dir    = f'post_transaction_trades_{config}'
images_subdir = 'impact_transaction_time_curve'
length        = 3
n_time_bins   = 30
power_exp     = 0.5
min_nb_child  = 10
show_fit      = False            # True: esegue e disegna il fit del decadimento (t > 1); False: solo i punti Y(t/T)
fit_model     = 'power_offset'  # 'power' | 'power_offset' | 'exp_offset' | 'all' (confronta tutti con chi2_red e AIC)
rng           = np.random.default_rng(42)


def _csv_has_data_rows(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    with open(path, 'r') as f:
        next(f, None)
        return next(f, None) is not None


for index_time in range(length):
    csv_path = os.path.join('database', output_dir, f'{config}_{index_time}.csv')
    if not _csv_has_data_rows(csv_path):
        if os.path.exists(csv_path):
            os.remove(csv_path)
        save_transactions(index_time, output_dir=output_dir, config=config)

# ── per-window: subdivide into fine time bins, estimate Y and Y_err ──────────
Y_values     = []
Y_err_values = []
t_centers    = []
t_err_values = []

paths = sorted(
    f for f in listdir(os.path.join('database', output_dir))
    if f.startswith(f'{config}_') and f.endswith('.csv')
)[:length]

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
                f'($\\chi^2_\\nu={pdata["chi2_red"]:.2f}$)',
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
        os.path.join('images', images_subdir, f'{config}_{output_dir}_impact_single_{index}.png'),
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
fits = []
if show_fit:
    if fit_model != 'all' and fit_model not in MODELS:
        raise ValueError(f"fit_model deve essere uno tra {list(MODELS) + ['all']}, non '{fit_model}'")

    fit_mask  = t_centers > 1.0
    order     = np.argsort(t_centers[fit_mask])
    t_fit     = t_centers[fit_mask][order]
    t_err_fit = t_err_values[fit_mask][order]
    Y_fit     = Y_values[fit_mask][order]
    Y_err_fit = Y_err_values[fit_mask][order]

    print(f'Points used for decay fit (t > 1.0): {len(t_fit)}')

    model_names = list(MODELS) if fit_model == 'all' else [fit_model]
    for name in model_names:
        k = len(MODELS[name]['names'])
        if len(t_fit) < k + 1:
            print(f'[{name}] punti insufficienti ({len(t_fit)} < {k + 1}): fit saltato.')
            continue
        try:
            res = fit_decay(name, t_fit, Y_fit, Y_err_fit, t_err_fit, rng)
        except (RuntimeError, ValueError) as e:
            print(f'[{name}] fit non convergito: {e}')
            continue
        fits.append(res)

        print(f'\n[{name}] chi2 = {res["chi2"]:.3f}, dof = {res["dof"]}, chi2_red = {res["chi2_red"]:.3f}, '
              f'AIC = {res["aic"]:.2f}, AICc = {res["aicc"]:.2f}')
        for nm, v, e, eb in zip(MODELS[name]['names'], res['popt'], res['perr'], res['perr_boot']):
            print(f'  {nm:6s} = {v:.4f} ± {e:.4f}  (bootstrap std: {eb:.4f})')

    if len(fits) > 1:
        best = min(fits, key=lambda r: r['aicc'] if np.isfinite(r['aicc']) else r['aic'])
        key = 'aicc' if np.isfinite(best['aicc']) else 'aic'
        print('\n── Confronto modelli (AIC basso = meglio; ΔAIC > ~2 significativo) ──')
        print(f'{"modello":14s}{"k":>3s}{"chi2_red":>10s}{"AIC":>10s}{"AICc":>10s}{"ΔAICc":>10s}')
        for r in sorted(fits, key=lambda r: r[key]):
            print(f'{r["name"]:14s}{len(MODELS[r["name"]]["names"]):3d}{r["chi2_red"]:10.3f}'
                  f'{r["aic"]:10.2f}{r["aicc"]:10.2f}{r[key] - best[key]:10.2f}')

# ── plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))

if fits:
    x_th = np.linspace(t_fit.min(), t_centers.max(), 300)
    for r in fits:
        spec = MODELS[r['name']]
        ax.plot(x_th, spec['func'](x_th, *r['popt']), label=spec['legend'](r['popt'], r['perr']),
                **spec['style'])

ax.errorbar(t_centers, Y_values, xerr=t_err_values, yerr=Y_err_values,
            linestyle='', marker='o', ms=4, color='C0', label=r'$Y(t/T)$')

ax.set_xlabel(r'$t / T$')
ax.set_ylabel(r'$I / \sqrt{Q}$')
ax.legend(fontsize=10 if len(fits) > 1 else 12)
ax.grid(True, which='both', ls='-')
plt.tight_layout()

os.makedirs(os.path.join('images', images_subdir), exist_ok=True)
suffix = f'_{fit_model}' if show_fit else '_nofit'
plt.savefig(os.path.join('images', images_subdir, f'{config}_{output_dir}_impact_time_curve{suffix}.png'), dpi=300)