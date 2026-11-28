"""
filter_meta_distribution.py
===========================
Legge i file dei metaordini generati da meta_creation_lmf.py (distribuiti secondo
una Pareto con esponente ~1.5 su NbChild) e li sottocampiona tramite rejection sampling
affinché la distribuzione empirica finale di NbChild segua una distribuzione target
a scelta (geometrica, esponenziale, poisson, pareto più ripida, ecc.).

Salva i risultati in una cartella dedicata:
    database\meta_<model>_dist_<target_dist>_<param_tag>
"""
import os
import numpy as np
import pandas as pd
from scipy import stats


def get_target_pmf(k_values, dist_name, params, k_min):
    """
    Calcola la Probability Mass Function (PMF) target normalizzata sul supporto k_values >= k_min.
    """
    k = np.asarray(k_values, dtype=float)

    if dist_name == 'geometric':
        # Distribuzione geometrica su k >= k_min: P(X = k) = p * (1 - p)^(k - k_min)
        p = params['p']
        pmf = p * ((1.0 - p) ** (k - k_min))

    elif dist_name == 'exponential':
        # Discretizzazione di una esponenziale su k >= k_min
        lam = params['lambda']
        pmf = np.exp(-lam * (k - k_min))

    elif dist_name == 'poisson':
        # Poisson traslata su k >= k_min
        mu = params['mu']
        pmf = stats.poisson.pmf(k - k_min, mu=mu)

    elif dist_name == 'pareto':
        # Legge di potenza più ripida (es. alpha > 1.5): P(X = k) ~ k^(-(alpha + 1))
        # Nota: se nella tua convenzione 1.5 è l'esponente della PDF, usa -(alpha + 1),
        # se 1.5 è direttamente l'esponente della PMF/CCDF, regola di conseguenza.
        alpha = params['alpha']
        pmf = k ** (-(alpha + 1.0))

    elif dist_name == 'lognormal':
        # Log-normale discretizzata su k >= k_min
        mu = params['mu']
        sigma = params['sigma']
        pmf = stats.lognorm.pdf(k, s=sigma, scale=np.exp(mu))

    else:
        raise ValueError(f"Distribuzione '{dist_name}' non supportata.")

    # Normalizza la PMF sul supporto osservato
    pmf_sum = pmf.sum()
    if pmf_sum <= 0:
        raise ValueError("La PMF target ha somma nulla sul supporto dei dati. Controlla i parametri.")
    return pmf / pmf_sum


def format_param_tag(params):
    """Crea una stringa pulita per il nome della cartella (es. p0.2_mu3)."""
    return "_".join(f"{k}{v}" for k, v in params.items())


def subsample_metaorders(df, dist_name, params, seed=42):
    """
    Applica rejection sampling discreto su NbChild per trasformare la distribuzione
    empirica di partenza nella distribuzione target.
    """
    rng = np.random.default_rng(seed)

    # 1. Distribuzione empirica di partenza P_emp(k)
    counts = df['NbChild'].value_counts().sort_index()
    k_values = counts.index.to_numpy()
    k_min = k_values.min()
    p_emp = counts.to_numpy() / len(df)

    # 2. Distribuzione target P_target(k)
    p_target = get_target_pmf(k_values, dist_name, params, k_min)

    # 3. Calcolo della costante di inviluppo M = max_k (P_target(k) / P_emp(k))
    #    La probabilità di accettazione per ogni k è: acc(k) = P_target(k) / (M * P_emp(k)) <= 1
    ratios = p_target / p_emp
    M = ratios.max()
    acc_probs = ratios / M

    # Mappa ogni NbChild alla sua probabilità di accettazione
    acc_map = dict(zip(k_values, acc_probs))
    row_acc_prob = df['NbChild'].map(acc_map).to_numpy()

    # 4. Estrazione casuale
    keep_mask = rng.random(len(df)) < row_acc_prob
    df_filtered = df[keep_mask].copy()

    retention_rate = len(df_filtered) / len(df)
    print(f"  -> Metaordini iniziali: {len(df):,} | Selezionati: {len(df_filtered):,} "
          f"(Retention: {retention_rate:.2%})")

    return df_filtered


if __name__ == '__main__':
    # =========================================================================
    # CONFIGURAZIONE UTENTE
    # =========================================================================
    model = 'lmf_emp_tim_param_0.3'
    seed = 42

    # Scelta della distribuzione target ('geometric', 'exponential', 'poisson', 'pareto', 'lognormal')
    target_dist = 'exponential'

    # Dizionario dei parametri associati a ciascuna distribuzione disponibile
    DIST_CONFIGS = {
        'geometric':   {'p': 0.3},               # Media ~ 1/p
        'exponential': {'lambda': 0.15},          # Tasso di decadimento
        'poisson':     {'mu': 5.0},               # Media traslata rispetto a n_filter
        'pareto':      {'alpha': 2.5},            # Deve essere >= esponente originale (1.5)
        'lognormal':   {'mu': 1.5, 'sigma': 0.8}, # Parametri log-scala
    }

    if target_dist not in DIST_CONFIGS:
        raise ValueError(f"Scegli target_dist tra: {list(DIST_CONFIGS.keys())}")

    selected_params = DIST_CONFIGS[target_dist]
    param_tag = format_param_tag(selected_params)

    # Cartella sorgente (output di meta_creation_lmf.py)
    base_meta_dir = os.path.join('database', f'meta_{model}' if model else 'meta')

    # Cartella di destinazione dipendente dalla distribuzione e dai parametri scelti
    out_meta_dir = os.path.join(
        'database',
        f"meta_{model}_dist_{target_dist}_{param_tag}" if model else f"meta_dist_{target_dist}_{param_tag}"
    )

    if not os.path.exists(base_meta_dir):
        raise FileNotFoundError(f"Cartella sorgente non trovata: {base_meta_dir}")

    os.makedirs(out_meta_dir, exist_ok=True)

    filename = 'meta_lmf.csv'

    in_path = os.path.join(base_meta_dir, filename)
    out_path = os.path.join(out_meta_dir, filename)

    print(f"Elaborazione {filename}...")
    df_meta = pd.read_csv(in_path)

    df_sampled = subsample_metaorders(
        df_meta,
        dist_name=target_dist,
        params=selected_params,
        seed=seed
    )

    df_sampled.to_csv(out_path, index=False)

    print("\nOperazione completata.")