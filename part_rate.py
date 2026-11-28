import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy.odr import ODR, Model, RealData
import os
from matplotlib.patches import Patch

def linear_func_odr(p, x):
    """Linear plane in log-space: log10(I) = p[0] + p[1]*log10(a) + p[2]*log10(b)."""
    return p[0] + p[1] * x[0] + p[2] * x[1]


def quadratic_func_odr(p, x):
    """Quadratic surface in log-space, with u = log10(a), v = log10(b):
    log10(I) = p[0] + p[1]*u + p[2]*v + p[3]*u**2 + p[4]*v**2 + p[5]*u*v."""
    u, v = x[0], x[1]
    return p[0] + p[1] * u + p[2] * v + p[3] * u**2 + p[4] * v**2 + p[5] * u * v


def power_law_odr(p, x):
    """Optional original-space power law: I = Y*a**delta*b**alpha."""
    return p[0] * x[0] ** p[1] * x[1] ** p[2]


def safe_err(std_col, count_col, mean_col=None, fallback=1e-8):
    """
    Standard error of the mean = std / sqrt(n); tiny fallback for bins with
    a single sample (same convention as impact_volume_curve.py).
    """
    err = np.where(count_col > 1, std_col / np.sqrt(count_col), fallback)
    return pd.Series(err, index=std_col.index)

def _assign_bins(df, n_bins=51):
    """Pulisce il df e assegna i bin logaritmici 2D (bin_a, bin_b)."""
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=['a', 'b', 'MetaImpact']).copy()
    df = df[(df['a'] > 0) & (df['b'] > 0)]
    if df.empty:
        raise ValueError('No valid positive a/b values to bin')
    bins_a = np.logspace(np.log10(df['a'].min()), np.log10(df['a'].max()), n_bins)
    bins_b = np.logspace(np.log10(df['b'].min()), np.log10(df['b'].max()), n_bins)
    df['bin_a'] = pd.cut(df['a'], bins=bins_a, include_lowest=True)
    df['bin_b'] = pd.cut(df['b'], bins=bins_b, include_lowest=True)
    return df


def _aggregate_bins(df):
    grouped = df.groupby(['bin_a', 'bin_b'], observed=True).agg(
        a_mean=('a', 'mean'), a_std=('a', 'std'),
        b_mean=('b', 'mean'), b_std=('b', 'std'),
        impact_mean=('MetaImpact', 'mean'),
        impact_std=('MetaImpact', 'std'),
        sample_count=('MetaImpact', 'count'),
    )
    grouped[['a_std', 'b_std', 'impact_std']] = grouped[['a_std', 'b_std', 'impact_std']].fillna(0)
    grouped['err'] = safe_err(grouped['impact_std'], grouped['sample_count'])
    grouped['a_err'] = safe_err(grouped['a_std'], grouped['sample_count'])
    grouped['b_err'] = safe_err(grouped['b_std'], grouped['sample_count'])
    return grouped


def compute_binned_stats(df, n_bins=51, sample_threshold_pct=0.01):
    """Bin original values with logarithmically spaced edges; never log the means."""
    grouped = _aggregate_bins(_assign_bins(df, n_bins))
    mask = grouped['sample_count'] > grouped['sample_count'].max() * sample_threshold_pct
    return grouped, mask


def rebin_selected(df, grouped, mask, n_bins_orig=51, n_rebin=31, min_count=1):
    """
    Prende i dati grezzi che cadono nei bin selezionati (mask) e li ribinna con una
    griglia log NUOVA, calcolata sul solo range dei punti selezionati.
    Così, anche se i bin selezionati sono pochi, il rebinning produce più punti per il fit.
    Ritorna (grouped_rebinned, mask_rebinned) con la stessa struttura di compute_binned_stats.
    """
    binned = _assign_bins(df, n_bins_orig)          # stessi edge usati in compute_binned_stats
    n = n_bins_orig
    sel = grouped.index[mask.to_numpy()]
    sel_keys = (sel.get_level_values(0).codes.astype(np.int64) * n
                + sel.get_level_values(1).codes.astype(np.int64))
    row_keys = (binned['bin_a'].cat.codes.to_numpy().astype(np.int64) * n
                + binned['bin_b'].cat.codes.to_numpy().astype(np.int64))
    sub = binned[np.isin(row_keys, sel_keys)].copy()
    if sub.empty or sub['a'].min() == sub['a'].max() or sub['b'].min() == sub['b'].max():
        return grouped[mask], mask[mask]

    edges_a = np.logspace(np.log10(sub['a'].min()), np.log10(sub['a'].max()), n_rebin)
    edges_b = np.logspace(np.log10(sub['b'].min()), np.log10(sub['b'].max()), n_rebin)
    sub['bin_a'] = pd.cut(sub['a'], bins=edges_a, include_lowest=True)
    sub['bin_b'] = pd.cut(sub['b'], bins=edges_b, include_lowest=True)

    g = _aggregate_bins(sub)
    g = g[g['sample_count'] >= min_count]
    return g, pd.Series(True, index=g.index)

def odr_regression(a, b, impact, zerr, xerr, yerr, model_kind='linear'):
    """ODR regression: log-space linear fit or original-space power law."""
    a, b, impact = (np.asarray(v, dtype=float) for v in (a, b, impact))
    ln10 = np.log(10)

    if model_kind == 'linear':
        # Fit in log space: log10(I) = log10(Y) + delta*log10(a) + alpha*log10(b)
        log_a = np.log10(a)
        log_b = np.log10(b)
        log_impact = np.log10(impact)

        x = np.vstack((log_a, log_b))
        # Error propagation for log10: sigma_log(v) = sigma_v / (v * ln(10))
        sx = np.vstack((
            np.maximum(xerr / (a * ln10), 1e-12),
            np.maximum(yerr / (b * ln10), 1e-12)
        ))
        sy = np.maximum(zerr / (impact * ln10), 1e-12)

        func = linear_func_odr
        beta0 = [float(np.mean(log_impact)), 0.5, 0.5]

        out = ODR(RealData(x, log_impact, sx=sx, sy=sy), Model(func), beta0=beta0).run()
        pred = func(out.beta, x)
        ss_tot = np.sum((log_impact - log_impact.mean())**2)
        r2 = 1 - np.sum((log_impact - pred)**2) / ss_tot if ss_tot > 0 else np.nan
        return out.beta, out.sd_beta, r2

    elif model_kind == 'quadratic':
        # Fit in log space: log10(I) = c + p1*u + p2*v + p3*u^2 + p4*v^2 + p5*u*v
        log_a = np.log10(a)
        log_b = np.log10(b)
        log_impact = np.log10(impact)

        x = np.vstack((log_a, log_b))
        sx = np.vstack((
            np.maximum(xerr / (a * ln10), 1e-12),
            np.maximum(yerr / (b * ln10), 1e-12)
        ))
        sy = np.maximum(zerr / (impact * ln10), 1e-12)

        func = quadratic_func_odr
        # Starting point: ordinary least squares on the quadratic design matrix
        design = np.column_stack((np.ones_like(log_a), log_a, log_b,
                                  log_a**2, log_b**2, log_a * log_b))
        beta0 = np.linalg.lstsq(design, log_impact, rcond=None)[0]

        out = ODR(RealData(x, log_impact, sx=sx, sy=sy), Model(func), beta0=beta0).run()
        pred = func(out.beta, x)
        ss_tot = np.sum((log_impact - log_impact.mean())**2)
        r2 = 1 - np.sum((log_impact - pred)**2) / ss_tot if ss_tot > 0 else np.nan
        return out.beta, out.sd_beta, r2

    elif model_kind == 'power_law':
        x = np.vstack((a, b))
        sx = np.vstack((np.maximum(xerr, 1e-12), np.maximum(yerr, 1e-12)))
        sy = np.maximum(zerr, 1e-12)
        func = power_law_odr
        beta0 = [float(np.median(impact) / (np.median(a)**0.5 * np.median(b)**0.5)), 0.5, 0.5]
        out = ODR(RealData(x, impact, sx=sx, sy=sy), Model(func), beta0=beta0).run()
        pred = func(out.beta, x)
        ss_tot = np.sum((impact - impact.mean())**2)
        r2 = 1 - np.sum((impact - pred)**2) / ss_tot if ss_tot > 0 else np.nan
        return out.beta, out.sd_beta, r2
    else:
        raise ValueError('model_kind must be linear, quadratic or power_law')


# =============================================================================
# PLOT FUNCTIONS
# =============================================================================

def plot_histogram_2d(df, n_hist=51, save_path='images\\part_rate\\part_rate_hist_2d.png'):
    plt.rcParams.update({
        'font.size': 16,
        'axes.titlesize': 22,
        'axes.labelsize': 20,
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'legend.fontsize': 15
    })
    valid = df[['a', 'b']].replace([np.inf, -np.inf], np.nan).dropna()
    valid = valid[(valid['a'] > 0) & (valid['b'] > 0)]
    x_edges = np.logspace(np.log10(valid['a'].min()), np.log10(valid['a'].max()), n_hist + 1)
    y_edges = np.logspace(np.log10(valid['b'].min()), np.log10(valid['b'].max()), n_hist + 1)
    counts, _, _ = np.histogram2d(valid['a'], valid['b'], bins=(x_edges, y_edges))
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.pcolormesh(x_edges, y_edges, counts.T, cmap='turbo', shading='auto')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$V/V_D$')
    ax.set_ylabel(r'$V/V_P$')
    fig.colorbar(im, ax=ax, label='Frequency')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def fit_label(popt, perr, r2, sse, mse, n_bins, model_kind):
    """Testo di legenda con i parametri di best fit (± errore), R2, SSE e MSE in log-spazio."""
    if model_kind == 'linear':
        return (rf"$\log_{{10}}Y = {popt[0]:.2f} \pm {perr[0]:.2f}$" "\n"
                rf"$\delta = {popt[1]:.3f} \pm {perr[1]:.3f}$" "\n"
                rf"$\alpha = {popt[2]:.3f} \pm {perr[2]:.3f}$" "\n"
                rf"$R^2 = {r2:.2g}$ (log scale)" "\n"
                rf"$SSE = {sse:.2g}$, $MSE = {mse:.2g}$" "\n"
                rf"$N_{{bins}} = {n_bins}$")
    if model_kind == 'quadratic':
        return (rf"$c = {popt[0]:.2f} \pm {perr[0]:.2f}$" "\n"
                rf"$b_u = {popt[1]:.3f} \pm {perr[1]:.3f}$, $b_v = {popt[2]:.3f} \pm {perr[2]:.3f}$" "\n"
                rf"$c_{{uu}} = {popt[3]:.3f} \pm {perr[3]:.3f}$, $c_{{vv}} = {popt[4]:.3f} \pm {perr[4]:.3f}$" "\n"
                rf"$c_{{uv}} = {popt[5]:.3f} \pm {perr[5]:.3f}$" "\n"
                rf"$R^2 = {r2:.4f}$ (log scale)" "\n"
                rf"$SSE = {sse:.2g}$, $MSE = {mse:.2g}$" "\n"
                rf"$N_{{bins}} = {n_bins}$")
    return (rf"$Y = {popt[0]:.2f} \pm {perr[0]:.2f}$" "\n"
            rf"$\delta = {popt[1]:.3f} \pm {perr[1]:.3f}$" "\n"
            rf"$\alpha = {popt[2]:.3f} \pm {perr[2]:.3f}$" "\n"
            rf"$R^2 = {r2:.2g}$" "\n"
            rf"$SSE = {sse:.2g}$, $MSE = {mse:.2g}$" "\n"
            rf"$N_{{bins}} = {n_bins}$")

def _arrays(g):
    a = g['a_mean'].to_numpy(); b = g['b_mean'].to_numpy(); imp = g['impact_mean'].to_numpy()
    xe = g['a_err'].to_numpy(); ye = g['b_err'].to_numpy(); ze = g['err'].to_numpy()
    v = (a > 0) & (b > 0) & (imp > 0)
    return a[v], b[v], imp[v], xe[v], ye[v], ze[v]


def _plot_surface(grouped, mask_significance, popt, perr, r2, model_kind,
                  save_path, show_discarded, show=False, rebinned=None):
    plt.rcParams.update({'font.size': 16, 'axes.titlesize': 22, 'axes.labelsize': 20,
                         'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 15})
    ln10 = np.log(10)

    sel_group = rebinned if rebinned is not None else grouped[mask_significance.loc[grouped.index]]
    un_group = grouped[~mask_significance.loc[grouped.index]]

    def logs(g):
        a, b, imp, xe, ye, ze = _arrays(g)
        return (np.log10(a), np.log10(b), np.log10(imp),
                xe / (a * ln10), ye / (b * ln10), ze / (imp * ln10))

    la, lb, li, lxe, lye, lze = logs(sel_group)
    ua, ub, ui, uxe, uye, uze = logs(un_group)
    n_bins = len(la)

    if model_kind == 'linear':
        pred = popt[0] + popt[1] * la + popt[2] * lb
    elif model_kind == 'quadratic':
        pred = (popt[0] + popt[1] * la + popt[2] * lb
                + popt[3] * la**2 + popt[4] * lb**2 + popt[5] * la * lb)
    else:
        pred = np.log10(popt[0] * (10**la)**popt[1] * (10**lb)**popt[2])
    sse = np.sum((li - pred)**2)
    mse = np.mean((li - pred)**2)

    ref_a = np.concatenate([la, ua]) if show_discarded else la
    ref_b = np.concatenate([lb, ub]) if show_discarded else lb
    a_s, b_s = np.meshgrid(np.linspace(ref_a.min(), ref_a.max(), 40),
                           np.linspace(ref_b.min(), ref_b.max(), 40))
    if model_kind == 'linear':
        z_s = popt[0] + popt[1] * a_s + popt[2] * b_s
    elif model_kind == 'quadratic':
        z_s = (popt[0] + popt[1] * a_s + popt[2] * b_s
               + popt[3] * a_s**2 + popt[4] * b_s**2 + popt[5] * a_s * b_s)
    else:
        z_s = np.log10(np.clip(popt[0] * ((10**a_s) ** popt[1]) * ((10**b_s) ** popt[2]), 1e-12, None))

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    if show_discarded and len(ua):
        ax.scatter(ua, ub, ui, s=15, color='gray', alpha=0.25, label='Discarded')
        ax.errorbar(ua, ub, ui, zerr=uze, xerr=uxe, yerr=uye,
                    fmt='none', ecolor='gray', elinewidth=0.5, alpha=0.15)

    ax.scatter(la, lb, li, s=30, color='tab:blue', alpha=0.9, edgecolors='k', linewidth=0.3,
               label='Selected (rebinned)' if rebinned is not None else 'Selected')
    ax.errorbar(la, lb, li, zerr=lze, xerr=lxe, yerr=lye,
                fmt='none', ecolor='tab:blue', elinewidth=1, alpha=0.7)

    ax.plot_surface(a_s, b_s, z_s, cmap='gray', alpha=0.4, edgecolor='none', rstride=1, cstride=1)
    ax.set_xlabel(r'$log_{10}(V/V_D)$', labelpad=10)
    ax.set_ylabel(r'$log_{10}(V/V_P)$', labelpad=10)
    ax.set_zlabel(r'$log_{10}(I)$', labelpad=20)
    ax.view_init(elev=25, azim=225)
    if show_discarded:
        ax.set_zlim([-4, 0])

    handles, _ = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor='gray', alpha=0.4, label='Best-fit surface'))
    handles.append(Patch(facecolor='none', edgecolor='none',
                         label=fit_label(popt, perr, r2, sse, mse, n_bins, model_kind)))
    legend = ax.legend(handles=handles, loc='upper left')
    legend.set_zorder(100)
    ax.tick_params(axis='z', pad=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.5)
    if show:
        plt.show()
    plt.close()


def plot_fit_surface(grouped, mask_significance, popt, perr, r2, model_kind='linear',
                     save_path='images\\part_rate\\part_rate_fit.png', rebinned=None):
    _plot_surface(grouped, mask_significance, popt, perr, r2, model_kind, save_path,
                  show_discarded=True, show=True, rebinned=rebinned)

def plot_fit_surface_selected(grouped, mask_significance, popt, perr, r2, model_kind='linear',
                              save_path='images\\part_rate\\part_rate_fit_selected.png', rebinned=None):
    _plot_surface(grouped, mask_significance, popt, perr, r2, model_kind, save_path,
                  show_discarded=False, show=True, rebinned=rebinned)

def plot_count_bars(grouped, mask_significance, save_path='images\\part_rate\\part_rate_counts.png'):
    plt.rcParams.update({
        'font.size': 16,
        'axes.titlesize': 22,
        'axes.labelsize': 20,
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'legend.fontsize': 15
    })
    a = grouped['a_mean'].to_numpy()
    b = grouped['b_mean'].to_numpy()
    impact = grouped['impact_mean'].to_numpy()
    counts = grouped['sample_count'].to_numpy()

    valid = (a > 0) & (b > 0) & (impact > 0)
    a, b, impact, counts = a[valid], b[valid], impact[valid], counts[valid]
    mask = mask_significance.loc[grouped.index][valid].to_numpy()

    log_a = np.log10(a)
    log_b = np.log10(b)

    elev, azim = 25, 245

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
    ax.view_init(elev=elev, azim=azim)

    dx = ((log_a.max() - log_a.min()) / 45) * 0.9
    dy = ((log_b.max() - log_b.min()) / 45) * 0.9
    z_floor = 0

    rgba_colors = np.zeros((len(log_a), 4))
    rgba_colors[~mask] = [0.85, 0.85, 0.85, 1.0]
    if np.any(mask):
        norm = plt.Normalize(vmin=counts[mask].min(), vmax=counts[mask].max())
        rgba_colors[mask] = cm.viridis(norm(counts[mask].astype(float)))

    az, el = np.deg2rad(azim), np.deg2rad(elev)
    cam_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az)])
    depth = log_a * cam_dir[0] + log_b * cam_dir[1]
    order = np.argsort(depth)

    for i in order:
        ax.bar3d(log_a[i] - dx / 2, log_b[i] - dy / 2, z_floor,
                 dx, dy, float(counts[i]),
                 color=rgba_colors[i], alpha=1.0,
                 edgecolor='black', linewidth=0.4, shade=False)

    ax.set_xlabel(r'$\log_{10}(V/V_D)$', labelpad=12)
    ax.set_ylabel(r'$\log_{10}(V/V_P)$', labelpad=12)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel('Count', labelpad=38, rotation=90)

    ax.tick_params(axis='z', pad=20)

    n_total = int(grouped['sample_count'].sum())
    n_sel = int(counts[mask].sum())
    frac = n_sel / n_total if n_total > 0 else np.nan
    legend_elements = [
        Patch(facecolor=[0.85, 0.85, 0.85, 1.0], edgecolor='black', linewidth=0.5, label='Discarded'),
        Patch(facecolor=cm.viridis(0.5), edgecolor='black', linewidth=0.5, label=f'Selected, thr = {THRESHOLD} ({100 * frac:.1f}%)')
    ]
    legend = ax.legend(handles=legend_elements, loc='upper left')
    legend.set_zorder(100)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.5)
    plt.close()

def _load_participation_df(dir_path, path, min_nb_child=1):
    if os.path.exists(os.path.join(dir_path, path + '_' + str(min_nb_child) + '.csv')):
        data_path = os.path.join(dir_path, path + '_' + str(min_nb_child) + '.csv')
    else:
        data_path = os.path.join(dir_path, path + '.csv')
    meta = pd.read_csv(data_path, sep=',', parse_dates=['BeginTime', 'EndTime'])
    meta = meta[meta['MetaVolume'] > 0]
    df = meta[['MetaVolume', 'DailyVolume', 'TradedVolume', 'NbChild', 'MetaImpact']].copy()
    df = df[df['NbChild'] > min_nb_child]
    df['ParticipationRate'] = df['MetaVolume'] / df['TradedVolume']
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=['ParticipationRate'])
    return df[df['ParticipationRate'] > 0]


def _process_and_fit(sub_df, n_bins=51):
    """Binning log in Q + fit ODR I = c Q^slope sui bin più popolati. Ritorna (punti, fit)."""
    bins = np.logspace(np.log10(sub_df['MetaVolume'].min()), np.log10(sub_df['MetaVolume'].max()), n_bins)
    d = sub_df.copy()
    d['bin'] = pd.cut(d['MetaVolume'], bins=bins, include_lowest=True)
    g = d.groupby('bin', observed=True).agg({'MetaVolume': ['mean', 'std', 'count'],
                                             'MetaImpact': ['mean', 'std']}).dropna()
    g.columns = ['Q_mean', 'Q_std', 'sample_count', 'I_mean', 'I_std']
    g = g[(g['Q_mean'] > 0) & (g['I_mean'] > 0)]
    if g.empty:
        return None, None
    pts = (g['Q_mean'].values, g['I_mean'].values)

    gf = g[g['sample_count'] > 0.5 * g['sample_count'].max()]
    if len(gf) <= 2:
        return pts, None
    x, y, c = gf['Q_mean'].values, gf['I_mean'].values, gf['sample_count'].values
    x_sem = np.where(c > 1, gf['Q_std'].values / np.sqrt(c), 1e-8)
    y_sem = np.where(c > 1, gf['I_std'].values / np.sqrt(c), 1e-8)
    lx, ly = np.log10(x), np.log10(y)
    out = ODR(RealData(lx, ly, sx=np.maximum(x_sem / (x * np.log(10)), 1e-6),
                       sy=np.maximum(y_sem / (y * np.log(10)), 1e-6)),
              Model(lambda p, t: p[0] * t + p[1]), beta0=[1.0, 0.0]).run()
    slope, intercept = out.beta
    r2 = 1 - np.sum((ly - (slope * lx + intercept))**2) / np.sum((ly - ly.mean())**2)
    xf = np.logspace(np.log10(x.min()), np.log10(x.max()), 100)
    return pts, (xf, 10**intercept * xf**slope, slope, out.sd_beta[0], r2)


def plot_impact_volume_by_fractions(dir_path, path, edges=None, min_nb_child=1, min_points=100,
                                    save_path='images/part_rate/impact_volume_fractions.png',
                                    dist_save_path=None, pr_max=1.0):
    """
    Come plot_impact_volume_by_deciles, ma i gruppi sono fasce FISSE di participation rate
    (default [0.0, 0.1, ..., 1.0]) invece di quantili: ogni fascia può avere un numero diverso
    di metaordini. Le fasce con meno di `min_points` metaordini vengono saltate.
    """
    plt.rcParams.update({'font.size': 12, 'axes.titlesize': 18, 'axes.labelsize': 16,
                         'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 11})
    edges = np.linspace(0.0, 1.0, 11) if edges is None else np.asarray(edges, dtype=float)

    df = _load_participation_df(dir_path, path, min_nb_child)

    df = df[df['ParticipationRate'] < pr_max]

    if df.empty:
        print("Nessun dato valido disponibile.")
        return
    pr = df['ParticipationRate'].to_numpy()
    cmap = plt.get_cmap('tab10', len(edges) - 1)

    if dist_save_path is None:
        dist_save_path = save_path.replace('impact_volume_fractions', 'part_rate_fractions_dist')

    # distribuzione del participation rate con le fasce evidenziate
    fig_d, ax_d = plt.subplots(figsize=(10, 6))
    ax_d.hist(pr, bins=np.linspace(0, max(1.0, pr.max()), 101), color='lightgray',
              edgecolor='black', linewidth=0.5)
    for i in range(len(edges) - 1):
        ax_d.axvspan(edges[i], edges[i + 1], color=cmap(i), alpha=0.2,
                     label=f'({edges[i]:.2g}, {edges[i + 1]:.2g}]')
        ax_d.axvline(edges[i], color=cmap(i), linestyle='--', linewidth=1)
    ax_d.set_yscale('log')
    ax_d.set_xlabel(r'$\phi = V / V_P$')
    ax_d.set_ylabel('Count')
    ax_d.grid(True, which='both', ls='--', alpha=0.3)
    ax_d.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(dist_save_path), exist_ok=True)
    fig_d.savefig(dist_save_path, dpi=300, bbox_inches='tight')
    plt.close(fig_d)

    fig, ax1 = plt.subplots(figsize=(11, 7))
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (pr > lo) & (pr <= hi)          # la prima fascia ha già pr > 0
        sub = df[in_bin]
        if len(sub) < min_points:
            print(f'Fascia ({lo:.2g}, {hi:.2g}]: {len(sub)} metaordini, saltata')
            continue
        pts, fit = _process_and_fit(sub)
        if pts is None:
            continue
        ax1.plot(pts[0], pts[1], linestyle='', marker='o', markersize=3.5, color=cmap(i))
        label = f'F{i + 1}'
        if fit is not None:
            xf, yf, slope, slope_err, r2 = fit
            ax1.plot(xf, yf, linestyle='--', linewidth=1.2, color=cmap(i),
                     label=f"{label}: ${slope:.3f} \\pm {slope_err:.3f}$ ($R^2={r2:.2f}$)")
        else:
            ax1.plot([], [], color=cmap(i), label=label)

    pts_all, fit_all = _process_and_fit(df)
    if pts_all is not None:
        ax1.plot(pts_all[0], pts_all[1], linestyle='', marker='o', markersize=5, color='black')
        if fit_all is not None:
            xf, yf, s, se, _ = fit_all
            ax1.plot(xf, yf, '-', linewidth=2.5, color='black', label=f"All Data ${s:.3f} \\pm {se:.3f}$")

    x_ref = np.logspace(-6, -2, 100)
    ax1.plot(x_ref, x_ref**0.5, '-', color='black', linewidth=1.2, label=r'$\sqrt{Q}$')

    ax1.set_xscale('log'); ax1.set_yscale('log')
    ax1.set_xlabel(r'$Q$'); ax1.set_ylabel(r'$I$')
    ax1.grid(True, which="both", ls="-", alpha=0.2)
    ax1.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)
    ax1.set_xlim([1e-6, 1e-2]); ax1.set_ylim([1e-3, 1e-1])

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Grafico salvato in: {save_path}")
    plt.close()

def plot_impact_volume_by_deciles(dir_path, path, n_deciles=10, min_nb_child=1, 
                                  save_path='images/part_rate/impact_volume_deciles.png',
                                  dist_save_path=None, pr_max=1.0):
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 18,
        'axes.labelsize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 11
    })

    if os.path.exists(os.path.join(dir_path, path + '_' + str(min_nb_child) + '.csv')):
        data_path = os.path.join(dir_path, path + '_' + str(min_nb_child) + '.csv')
    else:
        data_path = os.path.join(dir_path, path + '.csv')
        
    synthetic_meta = pd.read_csv(
        data_path,
        sep=',',
        parse_dates=['BeginTime', 'EndTime']
    )

    synthetic_meta = synthetic_meta[synthetic_meta['MetaVolume'] > 0]
    df_res = synthetic_meta[['MetaVolume', 'DailyVolume', 'TradedVolume', 'NbChild', 'MetaImpact']].copy()
    df_res = df_res[df_res['NbChild'] > min_nb_child]

    if df_res.empty:
        print("Nessun dato valido disponibile.")
        return

    df_res['ParticipationRate'] = df_res['MetaVolume'] / df_res['TradedVolume']

    df_res = df_res[df_res['ParticipationRate'] < pr_max]

    df_valid_pr = df_res.replace([np.inf, -np.inf], np.nan).dropna(subset=['ParticipationRate'])
    df_valid_pr = df_valid_pr[df_valid_pr['ParticipationRate'] > 0]

    try:
        df_valid_pr['decile'] = pd.qcut(df_valid_pr['ParticipationRate'], q=n_deciles, labels=False, duplicates='drop')
    except Exception as e:
        print(f"Errore nella creazione dei decili: {e}")
        return

    actual_deciles = sorted(df_valid_pr['decile'].unique())
    cmap = plt.get_cmap('tab10', len(actual_deciles))

    if dist_save_path is None:
        dist_save_path = save_path.replace('impact_volume_deciles', 'part_rate_deciles_dist')

    pr_array = df_valid_pr['ParticipationRate'].to_numpy()
    percentiles = np.linspace(0, 100, n_deciles + 1)
    decile_edges = np.percentile(pr_array, percentiles)

    fig_dist, ax_dist = plt.subplots(figsize=(10, 6))
    hist_bins_dist = np.logspace(np.log10(pr_array.min()), np.log10(pr_array.max()), 60)
    ax_dist.hist(pr_array, bins=hist_bins_dist, color='lightgray', edgecolor='black', linewidth=0.5, label='Distribution')

    for i in range(len(actual_deciles)):
        d_val = actual_deciles[i]
        left_edge = decile_edges[i]
        right_edge = decile_edges[i+1]
        color = cmap(i)
        ax_dist.axvspan(left_edge, right_edge, color=color, alpha=0.2, label=f'D{d_val+1}')
        ax_dist.axvline(left_edge, color=color, linestyle='--', linewidth=1)
    ax_dist.axvline(decile_edges[len(actual_deciles)], color=cmap(len(actual_deciles)-1), linestyle='--', linewidth=1)

    ax_dist.set_xscale('log')
    ax_dist.set_xlabel(r'$\phi = V / V_P$')
    ax_dist.set_ylabel('Count')
    ax_dist.grid(True, which='both', ls='--', alpha=0.3)
    ax_dist.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(dist_save_path), exist_ok=True)
    fig_dist.savefig(dist_save_path, dpi=300, bbox_inches='tight')
    print(f"Grafico della distribuzione dei decili salvato in: {dist_save_path}")
    plt.close(fig_dist)

    fig, ax1 = plt.subplots(figsize=(11, 7))

    all_x_min = []
    all_x_max = []

    def process_and_fit(sub_df):
        min_vol = sub_df['MetaVolume'].min()
        max_vol = sub_df['MetaVolume'].max()
        bins = np.logspace(np.log10(min_vol), np.log10(max_vol), 51)

        sub_df_binned = sub_df.copy()
        sub_df_binned['bin'] = pd.cut(sub_df_binned['MetaVolume'], bins=bins, include_lowest=True)

        grouped = sub_df_binned.groupby('bin', observed=True).agg({
            'MetaVolume': ['mean', 'std', 'count'],
            'MetaImpact': ['mean', 'std']
        }).dropna()

        grouped.columns = ['Q_mean', 'Q_std', 'sample_count', 'I_mean', 'I_std']
        grouped = grouped[(grouped['Q_mean'] > 0) & (grouped['I_mean'] > 0)]

        if grouped.empty:
            return None, None

        x_data = grouped['Q_mean'].values
        y_data = grouped['I_mean'].values

        max_samples = grouped['sample_count'].max()
        grouped_fit = grouped[grouped['sample_count'] > 0.5 * max_samples].copy()

        fit_res = None
        if len(grouped_fit) > 2:
            x_fit_data = grouped_fit['Q_mean'].values
            y_fit_data = grouped_fit['I_mean'].values
            counts = grouped_fit['sample_count'].values

            x_sem = np.where(counts > 1, grouped_fit['Q_std'].values / np.sqrt(counts), 1e-8)
            y_sem = np.where(counts > 1, grouped_fit['I_std'].values / np.sqrt(counts), 1e-8)

            log_x = np.log10(x_fit_data)
            log_y = np.log10(y_fit_data)

            sigma_log_x = np.maximum(x_sem / (x_fit_data * np.log(10)), 1e-6)
            sigma_log_y = np.maximum(y_sem / (y_fit_data * np.log(10)), 1e-6)

            def linear_func(p, x):
                return p[0] * x + p[1]

            model_odr = Model(linear_func)
            data_odr = RealData(log_x, log_y, sx=sigma_log_x, sy=sigma_log_y)
            
            odr = ODR(data_odr, model_odr, beta0=[1.0, 0.0])
            out = odr.run()

            slope, intercept = out.beta
            slope_err, _ = out.sd_beta

            x_fit = np.logspace(np.log10(x_fit_data.min()), np.log10(x_fit_data.max()), 100)
            y_fit = (10**intercept) * (x_fit**slope)

            pred_log = intercept + slope * log_x
            ss_tot = np.sum((log_y - np.mean(log_y))**2)
            ss_res = np.sum((log_y - pred_log)**2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
            
            fit_res = (x_fit, y_fit, slope, slope_err, r2)

        return (x_data, y_data), fit_res

    for i, d in enumerate(actual_deciles):
        sub_df = df_valid_pr[df_valid_pr['decile'] == d]
        if sub_df.empty:
            continue

        color = cmap(i)
        label_str = f'D{d+1}'

        data_pts, fit_res = process_and_fit(sub_df)
        if data_pts is None:
            continue

        x_data, y_data = data_pts
        all_x_min.append(np.min(x_data))
        all_x_max.append(np.max(x_data))

        ax1.plot(x_data, y_data, linestyle='', marker='o', markersize=3.5, color=color, alpha=1.0)

        if fit_res is not None:
            x_fit, y_fit, slope, slope_err, r2 = fit_res
            ax1.plot(
                x_fit, y_fit, linestyle='--', linewidth=1.2, color=color,
                label=f"{label_str}: ${slope:.3f} \\pm {slope_err:.3f}$ ($R^2={r2:.2f}$)"
            )

    data_pts_all, fit_res_all = process_and_fit(df_res)
    if data_pts_all is not None:
        x_data_all, y_data_all = data_pts_all
        all_x_min.append(np.min(x_data_all))
        all_x_max.append(np.max(x_data_all))
        
        ax1.plot(x_data_all, y_data_all, linestyle='', marker='o', markersize=5, color='black', alpha=1.0)

        if fit_res_all is not None:
            x_fit_all, y_fit_all, slope_all, slope_err_all, r2_all = fit_res_all
            ax1.plot(
                x_fit_all, y_fit_all, linestyle='-', linewidth=2.5, color='black',
                label=f"All Data ${slope_all:.3f} \\pm {slope_err_all:.3f}$"
            )

    if all_x_min and all_x_max:
        global_x_min = 1e-6 #min(all_x_min)
        global_x_max = 1e-2 #max(all_x_max)
        x_ref = np.logspace(np.log10(global_x_min), np.log10(global_x_max), 100)
        y_ref = x_ref**0.5
        ax1.plot(x_ref, y_ref, linestyle='-', color='black', linewidth=1.2, label=r'$\sqrt{Q}$')

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlabel(r'$Q$')
    ax1.set_ylabel(r'$I$', color='black')
    ax1.grid(True, which="both", ls="-", alpha=0.2)
    ax1.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)

    ax1.set_xlim([1e-6, 1e-2])
    ax1.set_ylim([1e-3, 1e-1])

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Grafico salvato in: {save_path}")
    plt.close()


def fit_and_report(g, model_kind, title):
    """Fit ODR sui bin di `g` (con impact_mean > 0) e stampa parametri, R2, SSE, MSE.
    Ritorna (popt, perr, r2)."""
    g = g[g['impact_mean'] > 0]
    a_f = g['a_mean'].to_numpy()
    b_f = g['b_mean'].to_numpy()
    i_f = g['impact_mean'].to_numpy()
    xerr_f = g['a_err'].to_numpy()
    yerr_f = g['b_err'].to_numpy()
    zerr_f = g['err'].to_numpy()

    popt, perr, r2 = odr_regression(a_f, b_f, i_f, zerr_f, xerr_f, yerr_f, model_kind=model_kind)

    # SSE e MSE in scala log
    log_a_f = np.log10(a_f)
    log_b_f = np.log10(b_f)
    log_i_f = np.log10(i_f)
    if model_kind == 'linear':
        log_pred_f = popt[0] + popt[1] * log_a_f + popt[2] * log_b_f
    elif model_kind == 'quadratic':
        log_pred_f = (popt[0] + popt[1] * log_a_f + popt[2] * log_b_f
                      + popt[3] * log_a_f**2 + popt[4] * log_b_f**2 + popt[5] * log_a_f * log_b_f)
    else:
        log_pred_f = np.log10(popt[0] * (10**log_a_f)**popt[1] * (10**log_b_f)**popt[2])
    sse_val = np.sum((log_i_f - log_pred_f)**2)
    mse_val = np.mean((log_i_f - log_pred_f)**2)

    print(f'\n=== {title} ===')
    if model_kind == 'linear':
        logY_val, delta_val, alpha_val = popt
        logY_err, delta_err, alpha_err = perr
        Y_val = 10**logY_val
        Y_err = Y_val * np.log(10) * logY_err
        print(f'log10(Y) = {logY_val:.6g} +/- {logY_err:.3g} (Y = {Y_val:.6g} +/- {Y_err:.3g})')
        print(f'delta = {delta_val:.6g} +/- {delta_err:.3g}')
        print(f'alpha = {alpha_val:.6g} +/- {alpha_err:.3g}')
    elif model_kind == 'quadratic':
        for name, val, err in zip(('c', 'b_u', 'b_v', 'c_uu', 'c_vv', 'c_uv'), popt, perr):
            print(f'{name} = {val:.6g} +/- {err:.3g}')
    else:
        for name, val, err in zip(('Y', 'delta', 'alpha'), popt, perr):
            print(f'{name}={val:.6g} +/- {err:.3g}')

    print(f'R2 (log scale)={r2:.2g}')
    print(f'SSE (log scale)={sse_val:.2g}')
    print(f'MSE (log scale)={mse_val:.2g}')
    print(f'Number of bins={len(a_f)}')
    return popt, perr, r2


if __name__ == '__main__':
    model = ''
    model = 'lmf_mix_emp_tim_param_0.3_b'
    #model = 'tim_param_0.3'
    model = 'lmf_emp_tim_param_0.3_dist_exponential_lambda0.15'
    #model = 'tim_0.0'
    #model = 'nn'

    DIR = os.path.join('database', f'meta{"" if model == "" else f"_{model}"}')

    nb_traders = 20
    kind = 'power'
    exp = '2.0'
    pareto_exp = 1.5

    algorithm = 'lmf'

    if algorithm == 'maitrier':
        if kind == 'uniform':
            conf = f'{nb_traders}_{kind}'
        else:
            conf = f'{nb_traders}_{kind}_{exp}'
    elif algorithm == 'lmf':
        conf = 'lmf'

    #conf = 's_lam0.3_hmmL_1.2'
    #conf = 's_2_hmm_1.5'
    #conf = 's_lam0.2-0.3-0.38_pf256_1.5_eps0-0.05-0.1_pfblk60000'
    #conf = 's_pfmix_burst_q0.727136_pc0.406272_af3.01794_1.5'
    #conf = 's_pfmix_burst_q0.76_pc0.24_af2.74_1.5'             # old
    #conf = 's_pfmix_burst_q0.739194_pc0.229153_af2.86149_1.5'   # new
    #conf = 's_pfmix_burst_fit'
    #conf = 's_pfmix_burst_q0.735_pc0.4192_af3.39_1.5'           # try


    print(conf, model)

    THRESHOLD = 0.01

    PR_MAX = 1.0 #0.99           # limite superiore (escluso) del participation rate; 1.0 = nessun suffisso nel nome cartella

    path = 'meta_' + conf
    PATH = f'meta_{conf}.csv'

    dir_path = os.path.join('database', f'meta{f"_{model}" if model != "" else ""}')

    MODEL_KIND = 'power_law'
    synthetic_meta = pd.read_csv(
        f'{DIR}\\{PATH}', sep=',', parse_dates=['BeginTime', 'EndTime']
    )
    df_res = synthetic_meta[['MetaVolume', 'TradedVolume', 'MetaImpact', 'NbChild']].copy()
    df_res = df_res[df_res['NbChild'] > 1]
    df_res['a'] = df_res['MetaVolume']
    df_res['b'] = df_res['MetaVolume'] / df_res['TradedVolume']

    df_res = df_res[df_res['b'] < PR_MAX]


    REBIN_BINS = 31        # n. di edge della nuova griglia (sul solo range selezionato)
    REBIN_MIN_COUNT = 5    # n. minimo di campioni per tenere un bin ribinnato

    grouped, mask_significance = compute_binned_stats(df_res, n_bins=51, sample_threshold_pct=THRESHOLD)
    rebinned, _ = rebin_selected(df_res, grouped, mask_significance,
                                 n_bins_orig=51, n_rebin=REBIN_BINS, min_count=REBIN_MIN_COUNT)
    selected = grouped[mask_significance]          # bin originali selezionati (prima del rebinning)

    prefix = f'{model}_' if model != '' else ''
    suffix = '' if PR_MAX == 1 else f'_prmax{PR_MAX:g}'
    out_name = f'{prefix}{conf}{suffix}'

    os.makedirs(f'images\\part_rate\\{out_name}', exist_ok=True)

    plot_histogram_2d(df_res, save_path=f'images\\part_rate\\{out_name}\\hist.png')

    # Fit 1: sui bin originali selezionati  -> fit.png
    popt, perr, r2 = fit_and_report(selected, MODEL_KIND, 'Fit sui bin selezionati (prima del rebinning)')
    # Fit 2: RIFATTO sui punti ribinnati    -> fit_selected.png
    popt_r, perr_r, r2_r = fit_and_report(rebinned, MODEL_KIND, 'Fit sui punti ribinnati')

    # Figura 1: Superficie di fit (bin originali) e punti scartati
    plot_fit_surface(grouped, mask_significance, popt, perr, r2, model_kind=MODEL_KIND,
                     save_path=f'images\\part_rate\\{out_name}\\fit.png')

    # Figura 1b: superficie del fit rifatto sui soli punti ribinnati
    plot_fit_surface_selected(grouped, mask_significance, popt_r, perr_r, r2_r, model_kind=MODEL_KIND,
                              save_path=f'images\\part_rate\\{out_name}\\fit_selected.png', rebinned=rebinned)

    # Figura 2: Istogramma 3D dei conteggi con colore basato sull'intensità
    plot_count_bars(grouped, mask_significance, save_path=f'images\\part_rate\\{out_name}\\counts.png')

    plot_impact_volume_by_deciles(
        dir_path=dir_path,
        path=path,
        n_deciles=10,
        min_nb_child=1,
        save_path=f'images/part_rate/{out_name}/impact_volume_deciles.png',
        dist_save_path=f'images/part_rate/{out_name}/deciles_dist.png',
        pr_max=PR_MAX
    )

    plot_impact_volume_by_fractions(
        dir_path=dir_path,
        path=path,
        edges=np.linspace(0.0, 1.0, 11),        # [0.0, 0.1, ..., 1.0]
        min_nb_child=1,
        save_path=f'images/part_rate/{out_name}/impact_volume_fractions.png',
        dist_save_path=f'images/part_rate/{out_name}/fractions_dist.png',
        pr_max=PR_MAX
    )