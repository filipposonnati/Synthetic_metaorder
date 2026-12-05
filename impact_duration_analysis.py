import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.odr import ODR, Model, RealData


def _select_participation(df, col="ParticipationRate", exclude_pi_one=True):
    """Selezione sul participation rate come in part_rate.py."""
    pr = df[col].to_numpy(dtype=float)
    keep = np.isfinite(pr) & (pr > 0)
    if exclude_pi_one:
        keep &= ~np.isclose(pr, 1.0, rtol=1e-9, atol=0.0)
        keep &= pr < 1.0
    return df[keep].copy()


def _load_meta_df(dir_path, path, min_nb_child=1, exclude_pi_one=True):
    """Carica il csv dei metaordini come in impact_volume_curve.py, aggiunge DurationMin e filtra su pi."""
    p_child = os.path.join(dir_path, f"{path}_{min_nb_child}.csv")
    data_path = p_child if os.path.exists(p_child) else os.path.join(dir_path, f"{path}.csv")

    meta = pd.read_csv(
        data_path,
        sep=",",
        parse_dates=["BeginTime", "EndTime"],
    )
    meta = meta[meta["MetaVolume"] > 0].copy()
    meta = meta[meta["NbChild"] > min_nb_child].copy()
    meta["DurationMin"] = (meta["EndTime"] - meta["BeginTime"]).dt.total_seconds() / 60.0

    if exclude_pi_one or "TradedVolume" in meta.columns:
        meta["ParticipationRate"] = meta["MetaVolume"] / meta["TradedVolume"]
        meta = _select_participation(meta, "ParticipationRate", exclude_pi_one=exclude_pi_one)

    return meta


def _process_and_fit(sub_df, n_bins=51):
    """Binning log in Q + fit ODR I = c * Q^slope sui bin piu' popolati (come impact_volume_curve.py)."""
    d = sub_df[sub_df["MetaVolume"] > 0].copy()
    if d.empty or d["MetaVolume"].min() == d["MetaVolume"].max():
        return None, None

    bins = np.logspace(
        np.log10(d["MetaVolume"].min()),
        np.log10(d["MetaVolume"].max()),
        n_bins,
    )
    d["bin"] = pd.cut(d["MetaVolume"], bins=bins, include_lowest=True)

    g = (
        d.groupby("bin", observed=True)
        .agg({"MetaVolume": ["mean", "std", "count"], "MetaImpact": ["mean", "std"]})
        .dropna()
    )
    g.columns = ["Q_mean", "Q_std", "sample_count", "I_mean", "I_std"]
    g = g[(g["Q_mean"] > 0) & (g["I_mean"] > 0)]
    if g.empty:
        return None, None

    pts = (g["Q_mean"].to_numpy(), g["I_mean"].to_numpy())

    gf = g[g["sample_count"] > 0.5 * g["sample_count"].max()]
    if len(gf) <= 2:
        return pts, None

    x = gf["Q_mean"].to_numpy()
    y = gf["I_mean"].to_numpy()
    c = gf["sample_count"].to_numpy()

    x_sem = np.where(c > 1, gf["Q_std"].to_numpy() / np.sqrt(c), 1e-8)
    y_sem = np.where(c > 1, gf["I_std"].to_numpy() / np.sqrt(c), 1e-8)

    lx = np.log10(x)
    ly = np.log10(y)
    sx = np.maximum(x_sem / (x * np.log(10)), 1e-6)
    sy = np.maximum(y_sem / (y * np.log(10)), 1e-6)

    out = ODR(RealData(lx, ly, sx=sx, sy=sy), Model(lambda p, t: p[0] * t + p[1]), beta0=[1.0, 0.0]).run()
    slope, intercept = out.beta
    r2 = 1 - np.sum((ly - (slope * lx + intercept)) ** 2) / np.sum((ly - ly.mean()) ** 2)
    xf = np.logspace(np.log10(x.min()), np.log10(x.max()), 100)
    return pts, (xf, (10**intercept) * (xf**slope), slope, out.sd_beta[0], r2)


def plot_impact_volume_by_duration_deciles(
    dir_path,
    path,
    n_deciles=10,
    min_nb_child=1,
    save_path="images/impact_duration/impact_volume_duration_deciles.png",
    dist_save_path=None,
    exclude_pi_one=True,
):
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 18,
            "axes.labelsize": 16,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
        }
    )

    df_all = _load_meta_df(
        dir_path, path, min_nb_child=min_nb_child, exclude_pi_one=exclude_pi_one
    )
    if df_all.empty:
        print("Nessun dato valido disponibile.")
        return

    # I decili si calcolano solo sui metaordini con durata in minuti strettamente positiva
    df_dur = df_all[df_all["DurationMin"] > 0].copy()
    if df_dur.empty:
        print("Nessun metaordine con DurationMin > 0.")
        return

    try:
        df_dur["decile"] = pd.qcut(
            df_dur["DurationMin"], q=n_deciles, labels=False, duplicates="drop"
        )
    except Exception as e:
        print(f"Errore nella creazione dei decili sulla durata in minuti: {e}")
        return

    actual_deciles = sorted(df_dur["decile"].dropna().unique())
    cmap = plt.get_cmap("tab10", len(actual_deciles))

    if dist_save_path is None:
        dist_save_path = save_path.replace(
            "impact_volume_duration_deciles", "duration_minutes_deciles_dist"
        )

    dur_array = df_dur["DurationMin"].to_numpy()
    percentiles = np.linspace(0, 100, len(actual_deciles) + 1)
    decile_edges = np.percentile(dur_array, percentiles)

    # 1) Distribuzione della durata in minuti con fasce dei decili
    fig_dist, ax_dist = plt.subplots(figsize=(10, 6))
    hist_bins_dist = np.logspace(np.log10(dur_array.min()), np.log10(dur_array.max()), 60)
    ax_dist.hist(
        dur_array,
        bins=hist_bins_dist,
        color="lightgray",
        edgecolor="black",
        linewidth=0.5,
        label="Distribution",
    )

    for i, d_val in enumerate(actual_deciles):
        color = cmap(i)
        ax_dist.axvspan(
            decile_edges[i], decile_edges[i + 1], color=color, alpha=0.2, label=f"D{int(d_val)+1}"
        )
        ax_dist.axvline(decile_edges[i], color=color, linestyle="--", linewidth=1)
    ax_dist.axvline(decile_edges[-1], color=cmap(len(actual_deciles) - 1), linestyle="--", linewidth=1)

    ax_dist.set_xscale("log")
    ax_dist.set_xlabel("Duration in minutes")
    ax_dist.set_ylabel("Count")
    ax_dist.grid(True, which="both", ls="--", alpha=0.3)
    ax_dist.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(dist_save_path), exist_ok=True)
    fig_dist.savefig(dist_save_path, dpi=300, bbox_inches="tight")
    print(f"Grafico della distribuzione dei decili salvato in: {dist_save_path}")
    plt.close(fig_dist)

    # 2) Impatto vs MetaVolume per ciascun decile di durata in minuti
    fig, ax1 = plt.subplots(figsize=(11, 7))

    for i, d in enumerate(actual_deciles):
        sub_df = df_dur[df_dur["decile"] == d]
        if sub_df.empty:
            continue

        color = cmap(i)
        label_str = f"D{int(d)+1}"

        data_pts, fit_res = _process_and_fit(sub_df)
        if data_pts is None:
            continue

        x_data, y_data = data_pts
        ax1.plot(x_data, y_data, linestyle="", marker="o", markersize=3.5, color=color, alpha=1.0)

        if fit_res is not None:
            x_fit, y_fit, slope, slope_err, r2 = fit_res
            ax1.plot(
                x_fit,
                y_fit,
                linestyle="--",
                linewidth=1.2,
                color=color,
                label=f"{label_str}: ${slope:.3f} \\pm {slope_err:.3f}$ ($R^2={r2:.2f}$)",
            )

    # Curva generale calcolata su df_all come in impact_volume_curve.py
    data_pts_all, fit_res_all = _process_and_fit(df_all)
    if data_pts_all is not None:
        x_data_all, y_data_all = data_pts_all
        ax1.plot(x_data_all, y_data_all, linestyle="", marker="o", markersize=5, color="black", alpha=1.0)

        if fit_res_all is not None:
            x_fit_all, y_fit_all, slope_all, slope_err_all, _ = fit_res_all
            ax1.plot(
                x_fit_all,
                y_fit_all,
                linestyle="-",
                linewidth=2.5,
                color="black",
                label=f"All Data ${slope_all:.3f} \\pm {slope_err_all:.3f}$",
            )

    x_ref = np.logspace(-6, -2, 100)
    ax1.plot(x_ref, x_ref**0.5, linestyle="-", color="black", linewidth=1.2, label=r"$\sqrt{Q}$")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"$Q$")
    ax1.set_ylabel(r"$I$", color="black")
    ax1.grid(True, which="both", ls="-", alpha=0.2)
    ax1.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=True)

    ax1.set_xlim([1e-6, 1e-2])
    ax1.set_ylim([1e-3, 1e-1])

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Grafico salvato in: {save_path}")
    plt.close()


if __name__ == "__main__":
    model = ""
    algorithm = "maitrier"
    nb_traders = 20
    kind = "powernb"
    exponent = 2.0
    pareto_exp = 1.5
    conf_override = None

    if conf_override:
        conf = conf_override
    elif algorithm == "maitrier":
        conf = f"{nb_traders}" if nb_traders == 1 else (
            f"{nb_traders}_{kind}" if kind == "uniform" else f"{nb_traders}_{kind}_{exponent}"
        )
    elif algorithm == "lmf":
        conf = "lmf"
    elif algorithm == "s":
        conf = f"s_{nb_traders}_lmf_{pareto_exp}"
    else:
        raise ValueError(f"algorithm sconosciuto: {algorithm!r}")

    #conf = "s_pfmixlam_burst_q0.665_pc0.241_lf0.196_af2.9_1.4"

    exclude_pi_one = False
    suffix = "_nopi1" if exclude_pi_one else ""

    dir_path = os.path.join("database", f"meta{f'_{model}' if model else ''}")
    path = f"meta_{conf}"
    prefix = f"{model}_" if model else ""
    out_name = f"{prefix}{conf}{suffix}"

    plot_impact_volume_by_duration_deciles(
        dir_path=dir_path,
        path=path,
        n_deciles=10,
        min_nb_child=1,
        save_path=f"images/impact_duration/{out_name}/impact_volume_duration_deciles.png",
        dist_save_path=f"images/impact_duration/{out_name}/duration_minutes_deciles_dist.png",
        exclude_pi_one=exclude_pi_one,
    )