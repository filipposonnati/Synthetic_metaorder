"""
ar_synthetic_market.py
======================
Come lmf_synthetic_market.py, ma i segni sono generati con il metodo di series_binary_ar.py:
sequenza binaria {-1,+1} ottenuta binarizzando un processo gaussiano AR(p) le cui
autocorrelazioni sono calibrate (via Van Vleck) sull'ACF reale dei segni (acf_binary.npy).
Volumi e prezzi: identici a lmf_synthetic_market.py (stessi modelli, stesso formato di output).

Non esistono metaordini: nel CSV si salvano solo (tempo, prezzo, volume, segno).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter

parent_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(parent_dir))

from lmf_synthetic_market import (open_real_data, save_simulated_data, load_volume_model,
                                  load_price_model, generate_volumes, generate_prices,
                                  MODELS_DIR, DEFAULT_DATA_DIR)

DEFAULT_ACF_PATH = Path("..") / "database" / "acf_binary.npy"


# ---------------------------------------------------------------------------
# Segni: AR(p) gaussiano -> binarizzazione (Van Vleck)
# ---------------------------------------------------------------------------
def calibrate_ar_signs(acf_path=DEFAULT_ACF_PATH, p_lags=1000):
    """Calcola UNA volta i coefficienti AR(p) e la std dell'innovazione dall'ACF binaria target.
    Ritorna dict(phi, std_e, target_rhos)."""
    acf_data = np.load(acf_path)
    target_rhos = np.asarray(acf_data[1:p_lags + 1], dtype=float)
    p = len(target_rhos)

    rhos_g = np.sin(np.pi / 2.0 * target_rhos)           # Van Vleck: binario -> gaussiano
    # Yule-Walker con matrice Toeplitz (prima colonna = [1, rho_1, ..., rho_{p-1}])
    phi = solve_toeplitz(np.concatenate([[1.0], rhos_g[:p - 1]]), rhos_g)
    var_e = 1.0 - float(phi @ rhos_g)
    if var_e <= 0:
        raise ValueError("La struttura di correlazione non e' stazionaria / definita positiva.")
    return {"phi": phi, "std_e": float(np.sqrt(var_e)), "target_rhos": target_rhos}


def generate_signs_ar(n_steps, ar_params, rng, burn_in=10000):
    """Sequenza di n_steps segni +-1 dal processo AR(p) gaussiano (varianza unitaria) binarizzato."""
    phi, std_e = ar_params["phi"], ar_params["std_e"]
    e = rng.normal(0.0, std_e, n_steps + burn_in)
    # x_t = sum_i phi_i x_{t-i} + e_t   ->   filtro IIR con denominatore [1, -phi]
    x = lfilter([1.0], np.concatenate([[1.0], -phi]), e)[burn_in:]
    return np.where(x >= 0, 1.0, -1.0)


# ---------------------------------------------------------------------------
# Simulazione giornaliera (stessa logica di lmf_synthetic_market.simulate_day)
# ---------------------------------------------------------------------------
def simulate_day(prices_real, volumes_real, signs_real, rng, *, ar_params,
                 volume_model, volume_params, price_model, price_params,
                 bootstrap, length_multiplier=1.0):
    """Ritorna (prices, volumes, signs)."""
    n_trades = int(len(prices_real) * length_multiplier)
    P0 = float(prices_real[0])
    p = int(price_params["p"])
    n_tot = n_trades + p

    signs_all = generate_signs_ar(n_tot, ar_params, rng)
    signed_real = np.abs(volumes_real) * signs_real
    vols_all = generate_volumes(n_tot, volumes_real, volume_model, volume_params, rng,
                                signed_real=signed_real)
    signed_all = signs_all * vols_all

    initial_v, sim_v = signed_all[:p], signed_all[p:]
    prices = generate_prices(price_model, price_params, sim_v, initial_v, P0, rng,
                             bootstrap=bootstrap)
    return prices, vols_all[p:], signs_all[p:]


def run(data_dir=DEFAULT_DATA_DIR,
        out_dir=Path("..") / "database" / "data_ar_emp_tim_param_0.3",
        models_dir=MODELS_DIR,
        acf_path=DEFAULT_ACF_PATH,
        p_lags=1000,
        volume_model="empirical",
        mem_dist="burr12",
        mem_p=1,
        mem_q=1,
        ar_order=1000,
        price_model="tim_parametric",
        delta=0.3,
        p_price=1000,
        bootstrap=True,
        length_multiplier=1.0,
        pattern="*.csv",
        seed=42):

    rng = np.random.default_rng(seed)
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ar_params = calibrate_ar_signs(acf_path, p_lags)
    volume_params = load_volume_model(volume_model, models_dir, ar_order, mem_p, mem_q, mem_dist)
    price_params = load_price_model(price_model, models_dir, delta, p_price)

    files = sorted(f for f in data_dir.glob(pattern) if f.is_file())
    if not files:
        raise FileNotFoundError(f"nessun file '{pattern}' in {data_dir}")

    print(f"Simulazione giorno per giorno | segni AR({len(ar_params['phi'])}) binarizzato | "
          f"multiplier={length_multiplier}")

    n_done = 0
    for f in files:
        timestamps, prices_real, volumes_real, signs_real = open_real_data(f.name, data_dir)
        n_trades_target = int(len(prices_real) * length_multiplier)

        try:
            prices, volumes, signs = simulate_day(
                prices_real, volumes_real, signs_real, rng, ar_params=ar_params,
                volume_model=volume_model, volume_params=volume_params,
                price_model=price_model, price_params=price_params,
                bootstrap=bootstrap, length_multiplier=length_multiplier)
        except ValueError as e:
            print(f"  !! Giorno {f.name} saltato: {e}")
            continue

        if length_multiplier != 1.0 and len(timestamps) > 1:
            x_old = np.arange(len(timestamps))
            x_new = np.linspace(0, len(timestamps) - 1, n_trades_target)
            timestamps = np.interp(x_new, x_old, timestamps)
        elif len(timestamps) <= 1:
            timestamps = np.full(n_trades_target, timestamps[0] if len(timestamps) else 0.0)

        save_simulated_data(out_dir / f.name, timestamps, prices, volumes, signs)
        n_done += 1
        print(f"  -> Giorno {f.name} completato ({n_trades_target} trade).")

    print(f"\nSimulazione completata: {n_done}/{len(files)} giorni generati.")


if __name__ == "__main__":
    run(
        data_dir=DEFAULT_DATA_DIR,
        out_dir=Path("..") / "database" / "data_gaussian_emp_tim_param_0.3",
        acf_path=DEFAULT_ACF_PATH,
        p_lags=1000,
        volume_model="empirical",
        price_model="tim_parametric",
        delta=0.3,
        p_price=1000,
        bootstrap=True,
        length_multiplier=1.0,
        seed=42,
    )