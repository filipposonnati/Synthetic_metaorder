"""
lmf_synthetic_market.py
=======================
Simulatore di mercato sintetico, giorno per giorno.

Modalita' di generazione dei segni (lmf_mode):
  'n'               : LMF a N trader fissi
  'lambda'          : lambda-model
  'mixture'         : lmf_mixture_burst         (lenta lambda + veloce a pool fisso)   -> mixture_params
  'mixture_lambda'  : lmf_mixture_burst_lambda  (lenta lambda + veloce lambda)         -> mixture_params_lambda
"""

import sys
from pathlib import Path

import numpy as np

parent_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(parent_dir))

from lmf import simulate_lmf, simulate_lmf_lambda
from lmf_mixture_burst import simulate_lmf_mixture
from lmf_mixture_burst_lambda import simulate_lmf_mixture as simulate_lmf_mixture_lambda
import volumes_generation as vg
import tim
import tim_parametric

import pandas as pd

DEFAULT_DATA_DIR = Path("..") / "database" / "data"


def open_real_data(filename, data_dir=DEFAULT_DATA_DIR):
    """Legge un giorno reale. Ritorna (timestamps, prices, volumes, signs)."""
    df = pd.read_csv(Path(data_dir) / filename, header=None)
    return (df[0].to_numpy(dtype=float), df[1].to_numpy(dtype=float),
            np.abs(df[2].to_numpy(dtype=float)), df[3].to_numpy(dtype=float))


def save_simulated_data(path, timestamps, prices, volumes, signs, meta_ids=None, origins=None):
    """Salva un giorno sintetico nello stesso formato dei dati reali."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = {0: np.asarray(timestamps, dtype=float),
            1: np.asarray(prices, dtype=float),
            2: np.asarray(volumes, dtype=float),
            3: np.asarray(signs).astype(int)}
    if meta_ids is not None:
        cols[4] = np.asarray(meta_ids).astype(np.int64)
    if origins is not None:
        cols[5] = np.asarray(origins).astype(np.int8)
    pd.DataFrame(cols).to_csv(path, header=False, index=False)


DEFAULT_OUT_DIR = Path("..") / "database" / "data_synthetic"
MODELS_DIR = Path("..") / "models"


def _load(path, loader, what):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"modello {what} non trovato: {path}")
    return loader(path)


def load_volume_model(volume_model, models_dir, p_ar, mem_p, mem_q, mem_dist):
    if volume_model in ("empirical", "normal_abs"):
        return None
    if volume_model == "log_ar":
        name = f"logar_{p_ar}"
    elif volume_model == "mem_acd":
        name = f"mem_{mem_dist}_{mem_p}_{mem_q}"
    else:
        raise ValueError(f"volume_model sconosciuto: {volume_model!r}")
    return _load(Path(models_dir) / name / "model.npz", vg.load_volume_model, name)


def load_price_model(price_model, models_dir, delta, p_price):
    if price_model == "tim":
        name = f"tim_{delta}_{p_price}"
        return _load(Path(models_dir) / name / "model.npz", tim.load_impact_model, name)
    if price_model == "tim_parametric":
        name = f"tim_param_{delta}_{p_price}"
        return _load(Path(models_dir) / name / "model.npz", tim_parametric.load_tim_param_model, name)
    raise ValueError(f"price_model sconosciuto: {price_model!r}")


def generate_signs(n_steps, lmf_mode, alpha, n_traders, lambda_lmf, mixture_params,
                   mixture_params_lambda=None):
    origins = None
    if lmf_mode == 'n':
        signs, meta_ids = simulate_lmf(alpha, n_traders, n_steps, return_meta_ids=True)
    elif lmf_mode == 'lambda':
        signs, _, _, meta_ids = simulate_lmf_lambda(alpha, lambda_lmf, n_steps, return_meta_ids=True)
    elif lmf_mode == 'mixture':
        signs, meta_ids, origins = simulate_lmf_mixture(n_steps=n_steps, **mixture_params)
    elif lmf_mode == 'mixture_lambda':
        signs, meta_ids, origins = simulate_lmf_mixture_lambda(n_steps=n_steps, **(mixture_params_lambda or {}))
    else:
        raise ValueError(f"lmf_mode sconosciuto: {lmf_mode!r} (usare 'n' | 'lambda' | 'mixture' | 'mixture_lambda')")
    return (np.asarray(signs, dtype=float), 
            np.asarray(meta_ids, dtype=np.int64), 
            np.asarray(origins, dtype=np.int8) if origins is not None else None)


def generate_volumes(n_steps, volumes_real, volume_model, volume_params, rng, signed_real):
    if volume_model == "empirical":
        return vg.sample_empirical_volumes(np.abs(volumes_real), n_steps, rng)
    if volume_model == "log_ar":
        return vg.simulate_ar_log_volume(volume_params, n_steps, rng)
    if volume_model == "mem_acd":
        return vg.simulate_mem_acd(volume_params, n_steps, rng)
    if volume_model == "normal_abs":
        if signed_real is None:
            raise ValueError("normal_abs richiede i volumi reali con segno del giorno")
        params = vg.fit_normal_signed_volume(signed_real)
        return vg.simulate_normal_abs_volume(params, n_steps, rng)
    raise ValueError(f"volume_model sconosciuto: {volume_model!r}")


def _tim_parametric_prices(rm, sim_v, initial_v, P0, rng, bootstrap):
    p = rm["p"]
    n = len(sim_v)
    K = tim_parametric.return_kernel(rm["beta"], rm["kernel_L"])
    tv = tim_parametric.power_transform(np.concatenate([initial_v, sim_v]), rm["delta"])
    X = tim_parametric._conv(tv, K)[p:p + n]

    if bootstrap:
        shocks = rm["resid"][rng.integers(0, len(rm["resid"]), size=n)]
    else:
        shocks = rng.normal(0.0, np.sqrt(rm["sigma2"]), n)
    sim_r = rm["const"] + rm["sigma_f"] * X + shocks
    return P0 * np.exp(np.concatenate([[0.0], np.cumsum(sim_r[:-1])]))


def generate_prices(price_model, price_params, sim_v, initial_v, P0, rng, bootstrap=True):
    if price_model == "tim":
        rm = price_params["return_model"]
        prices, _ = tim.return_simulate(rm, sim_v, initial_v, initial_price=P0,
                                        seed=rng.integers(0, 2**31 - 1),
                                        bootstrap=bootstrap)
        return prices
    if price_model == "tim_parametric":
        return _tim_parametric_prices(price_params["return_model"], sim_v, initial_v,
                                 P0, rng, bootstrap)
    raise ValueError(f"price_model sconosciuto: {price_model!r}")


def simulate_day(prices_real, volumes_real, signs_real, rng, lmf_mode, *,
                 alpha, n_traders, lambda_lmf,
                 volume_model, volume_params,
                 price_model, price_params, mixture_params, bootstrap,
                 mixture_params_lambda=None,
                 length_multiplier=1.0):
    """Ritorna (prices, volumes, signs, meta_ids, origins) con lunghezza scalata da length_multiplier."""
    n_trades = int(len(prices_real) * length_multiplier)
    P0 = float(prices_real[0])
    p = int(price_params["p"])
    n_tot = n_trades + p

    signs_all, ids_all, origins_all = generate_signs(n_tot, lmf_mode, alpha, n_traders, lambda_lmf,
                                                     mixture_params, mixture_params_lambda)
    signed_real = np.abs(volumes_real) * signs_real
    vols_all = generate_volumes(n_tot, volumes_real, volume_model, volume_params, rng, signed_real=signed_real)
    signed_all = signs_all * vols_all

    initial_v, sim_v = signed_all[:p], signed_all[p:]
    prices = generate_prices(price_model, price_params, sim_v, initial_v, P0, rng, bootstrap=bootstrap)
    
    origins_out = origins_all[p:] if origins_all is not None else None
    return prices, vols_all[p:], signs_all[p:], ids_all[p:], origins_out


def run(data_dir=DEFAULT_DATA_DIR,
        out_dir=DEFAULT_OUT_DIR,
        models_dir=MODELS_DIR,
        lmf_mode='lambda',            # 'n' | 'lambda' | 'mixture' | 'mixture_lambda'
        alpha=1.5,
        n_traders=None,
        lambda_lmf=0.3,
        save_meta_ids=True,
        volume_model="empirical",
        mem_dist="burr12",
        mem_p=1,
        mem_q=1,
        ar_order=1000,
        price_model="tim",
        delta=0.0,
        p_price=1000,
        mixture_params={},            # parametri di lmf_mixture_burst         (lmf_mode='mixture')
        mixture_params_lambda={},     # parametri di lmf_mixture_burst_lambda  (lmf_mode='mixture_lambda')
        bootstrap=True,
        length_multiplier=1.0,        # <--- Parametro per incrementare la lunghezza
        pattern="*.csv",
        seed=42):

    rng = np.random.default_rng(seed)
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    volume_params = load_volume_model(volume_model, models_dir, ar_order,
                                      mem_p, mem_q, mem_dist)
    price_params = load_price_model(price_model, models_dir, delta, p_price)

    files = sorted(f for f in data_dir.glob(pattern) if f.is_file())
    if not files:
        raise FileNotFoundError(f"nessun file '{pattern}' in {data_dir}")

    print(f"Simulazione giorno per giorno | lmf_mode={lmf_mode} | multiplier={length_multiplier} | "
          f"meta_ids={'si' if save_meta_ids else 'no'}")

    n_done = 0
    for f in files:
        timestamps, prices_real, volumes_real, signs_real = open_real_data(f.name, data_dir)
        n_trades_target = int(len(prices_real) * length_multiplier)

        try:
            prices, volumes, signs, meta_ids, origins = simulate_day(
                prices_real, volumes_real, signs_real, rng, lmf_mode,
                alpha=alpha, n_traders=n_traders, lambda_lmf=lambda_lmf,
                volume_model=volume_model, volume_params=volume_params,
                price_model=price_model, price_params=price_params, mixture_params=mixture_params,
                mixture_params_lambda=mixture_params_lambda,
                bootstrap=bootstrap, length_multiplier=length_multiplier)
        except ValueError as e:
            print(f"  !! Giorno {f.name} saltato: {e}")
            continue

        # Rimappa i timestamp: gli n_trades_target trade restano dentro la finestra del giorno reale
        if length_multiplier != 1.0 and len(timestamps) > 1:
            x_old = np.arange(len(timestamps))
            x_new = np.linspace(0, len(timestamps) - 1, n_trades_target)
            timestamps = np.interp(x_new, x_old, timestamps)
        elif len(timestamps) <= 1:
            timestamps = np.full(n_trades_target, timestamps[0] if len(timestamps) else 0.0)

        save_simulated_data(
            out_dir / f.name, timestamps, prices, volumes, signs,
            meta_ids=meta_ids if save_meta_ids else None,
            origins=origins if (save_meta_ids and origins is not None) else None
        )
        n_done += 1
        print(f"  -> Giorno {f.name} completato ({n_trades_target} trade).")

    print(f"\nSimulazione completata: {n_done}/{len(files)} giorni generati.")


if __name__ == "__main__":
    run(
        data_dir=DEFAULT_DATA_DIR,
        out_dir=Path("..") / "database" / "data_lmf_mix_lam_emp_tim_param_0.3",
        lmf_mode='mixture_lambda', # 'n' | 'lambda' | 'mixture' | 'mixture_lambda'
        alpha=1.5,
        n_traders=100,
        lambda_lmf=0.3,
        save_meta_ids=True,
        volume_model="empirical",
        price_model="tim_parametric",
        delta=0.3,
        p_price=1000,
        # --- lmf_mode='mixture' (lmf_mixture_burst: veloce a pool fisso, n_fast) ---
        mixture_params={"q": 0.7271357959817075, "n_fast": 1, "alpha_f": 3.017942351947882, "alpha_s": 1.5, "lam_s": 0.20093702627834187, "p_rand": 0.09694934878819295, "p_burst": 0.4062723539276749, "p_geom": 0.6},
        #mixture_params={"q": 0.7391936242190824, "n_fast": 4, "alpha_f": 2.8614939795491496, "alpha_s": 1.5, "lam_s": 0.42201024379363816, "p_rand": 0.017483823458902304, "p_burst": 0.22915331834679695, "p_geom": 0.6},
        # --- lmf_mode='mixture_lambda' (lmf_mixture_burst_lambda: veloce lambda-model, lam_f) ---
        # valori segnaposto: sostituire con quelli fittati da lmf_mixture_fit_binned_lambda
        mixture_params_lambda={"q": 0.665, "alpha_f": 2.90, "lam_f": 0.196, "alpha_s": 1.5, "lam_s": 0.273, "p_rand": 0.106, "p_burst": 0.241, "p_geom": 0.6},
        bootstrap=True,
        length_multiplier=1.0,
        seed=42,
    )