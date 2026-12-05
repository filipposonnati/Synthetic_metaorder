import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import random, datetime
from scipy.stats import powerlaw as sp_powerlaw, pareto as sp_pareto, chisquare, kstest
from os import listdir
import re

"""
UNIFIED METHODS MODULE
======================

Distribution types:
  1. kind='power'         → Zipf (deterministic): w(k) = k^(-alpha) [EXACT]
  2. kind='powerpareto'   → Pareto (stochastic): samples from Pareto(alpha) [RANDOM]
  3. kind='powerscipy'    → PowerLaw (stochastic): samples from scipy.stats.powerlaw(alpha) on [0,1] [RANDOM]
  4. kind='powernb'       → Notebook style: powerlaw.rvs(int(alpha), size=N), unsorted, single draw [PERSISTENT]
  5. kind='uniform'       → Uniform distribution (all traders equal weight)

Usage:
  metaorders_agg, sorted_trades = generate(path, nb_traders, kind='power', exponent=2.0)
  agg_slim = generate_slim(path, nb_traders, kind='powerpareto', exponent=2.0)
  verify_distributions(nb_traders=20, n_samples=10_000_000, kind='powerscipy', power_exponent=2.0)
"""

_POWERNB_WEIGHTS = {}


def reset_weights():
    """Reset persisted trader weights (e.g., for kind='powernb')."""
    _POWERNB_WEIGHTS.clear()


# ============================================================================
#  CORE FUNCTIONS: generate() and generate_slim()
# ============================================================================

def generate(path, nb_traders, kind, exponent, start_id=0, data_dir='database\\data'):
    '''
    Generate metaorders from trades, and compute the partial impact 
    (intra-metaorder impact) and partial volume (intra-metaorder volume)
    for each child trade and then normalizes these partial features by the metaorder total.
    
    Parameters
    ----------
    path : str
        Path to the CSV file (relative to data_dir)
    nb_traders : int
        Number of traders
    kind : str
        'power', 'powerpareto', 'powerscipy', 'powernb', or 'uniform'
    exponent : float
        Alpha parameter for the power law / Pareto distribution
    start_id : int
        Starting metaorder ID (default 0)
    data_dir : str
        Base directory for data files (default 'database\\data')
    
    Returns
    -------
    metaorders_agg : pd.DataFrame
        Aggregated metaorder statistics
    sorted_trades : pd.DataFrame
        Individual trades with computed features
    '''
    trades = pd.read_csv(f"{data_dir}\\{path}", header=None)
    t = np.array(trades[0])

    date_match = re.search(r'(\d{4})[-_]?(\d{2})[-_]?(\d{2})', path)

    if date_match:
        year, month, day = date_match.groups()
        date_string = f"{year}-{month}-{day}"
    else:
        # Fallback default date if no YYYY-MM-DD pattern exists in filename
        date_string = "2020-01-01"

    start_of_day_dt = pd.to_datetime(date_string)
    time_delta = pd.to_timedelta(t, unit='s')
    timestamp = start_of_day_dt + time_delta

    prices = np.array(trades[1])
    volumes = np.array(trades[2])
    signs = np.array(trades[3])

    # Create DataFrame
    trades = pd.DataFrame({
        'timestamp': timestamp,
        'sign': signs,
        'quantity': volumes,
        'price': prices
    })

    trades['day'] = trades['timestamp'].dt.date
    trades.sort_values('timestamp', inplace=True)
    
    # Calculate daily volatility and volume
    daily_stats = trades.groupby('day').agg(
        DailySigma=('price', lambda x: (x.max() - x.min()) / x.iloc[0]),
        DailyVolume=('quantity', 'sum')
    ).reset_index()

    trades = trades.merge(daily_stats, on='day', how='left')
    trades['BeginMid'] = np.log(trades['price']) / trades['DailySigma']
    trades['EndTime'] = trades['timestamp']
    trades['EndMid'] = trades['BeginMid'].shift(-1)

    trades.drop(trades.tail(1).index, inplace=True)

    # Volumes normalization
    trades['Volume'] = trades['quantity'] / trades['DailyVolume']

    trades['EndTransactionTime'] = trades['Volume'].cumsum()
    trades['BeginTransactionTime'] = trades['EndTransactionTime'] - trades['Volume']

    trades.drop(columns=['price', 'quantity', 'DailySigma'], inplace=True)

    trades = trades.rename(columns={'timestamp': 'BeginTime'})

    # Attribute traders to trades
    trades['trader'] = mapping_function(trades, nb_traders, kind, exponent)

    # Identify Metaorders
    sorted_trades = trades.sort_values(['trader', 'BeginTime']).reset_index(drop=True)
    
    # Calculate metaid
    sorted_trades['metaid'] = np.where(
        (sorted_trades['trader'] != sorted_trades['trader'].shift()) | 
        (sorted_trades.sign.shift() != sorted_trades.sign) | 
        (sorted_trades.day != sorted_trades.day.shift()), 
        1, 0
    ).cumsum() + start_id

    # Volume traded by everyone until a certain point, starting from the beginning of the meta-order
    start_t = sorted_trades.groupby('metaid')['BeginTransactionTime'].transform('first')
    sorted_trades['TradedVolume'] = sorted_trades['EndTransactionTime'] - start_t

    # Partial impact
    start_prices = sorted_trades.groupby('metaid')['BeginMid'].transform('first')
    sorted_trades['PartialImpact'] = (sorted_trades['EndMid'] - start_prices) * sorted_trades['sign']

    # Partial volume
    sorted_trades['PartialVolume'] = sorted_trades.groupby('metaid')['Volume'].cumsum()

    # Aggregate metaorders
    metaorders_agg = sorted_trades.groupby('metaid').agg({
        'sign': 'first', 
        'BeginMid': 'first', 
        'EndMid': 'last',
        'trader': 'first',
        'BeginTime': 'first', 
        'EndTime': 'last',
        'Volume': 'sum',
        'TradedVolume': 'last',
        'DailyVolume': 'first',
        'BeginTransactionTime': 'first',
        'EndTransactionTime': 'last'
    }).reset_index()

    sorted_trades['TradedVolume'] = sorted_trades['TradedVolume'] / sorted_trades.groupby('metaid')['TradedVolume'].transform('last')

    nb_child = sorted_trades.groupby('metaid').size().reset_index(name='NbChild')
    metaorders_agg = metaorders_agg.merge(nb_child, on='metaid')

    sorted_trades['NbChild'] = sorted_trades.groupby('metaid')['trader'].transform('count')
    sorted_trades['MetaVolume'] = sorted_trades.groupby('metaid')['PartialVolume'].transform('last')

    begintime = sorted_trades.groupby('metaid')['BeginTime'].transform('first')
    endtime = sorted_trades.groupby('metaid')['EndTime'].transform('last')

    sorted_trades['MetaDuration'] = (endtime - begintime).dt.total_seconds()
    sorted_trades['ElapsedTime'] = (sorted_trades['BeginTime'] - begintime).dt.total_seconds()

    sorted_trades['Ratio'] = sorted_trades['PartialImpact'] / np.sqrt(sorted_trades['MetaVolume'])

    for col in ['EndTime', 'day', 'EndTransactionTime']:
        if col in sorted_trades.columns:
            del sorted_trades[col]

    metaorders_agg['MetaImpact'] = (metaorders_agg['EndMid'] - metaorders_agg['BeginMid']) * metaorders_agg['sign']

    metaorders_agg = metaorders_agg.rename(columns={
        'Volume': 'MetaVolume', 'Impact': 'MetaImpact', 'TransactionTime': 'BeginTransactionTime'
    })

    metaorders_agg['Ratio'] = metaorders_agg['MetaImpact'] / np.sqrt(metaorders_agg['MetaVolume'])

    return metaorders_agg, sorted_trades


def generate_slim(path, nb_traders, kind, exponent, data_dir='database\\data'):
    """
    Lightweight version of generate() that returns only the three columns
    needed for the impact/volume study: MetaVolume, MetaImpact, NbChild.
 
    Skips all partial-impact, partial-volume, and time-series bookkeeping,
    so memory and CPU usage scale much better when collecting large samples.
    """
    trades = pd.read_csv(f"{data_dir}\\{path}", header=None)
    t = np.array(trades[0])
 
    date_match = re.search(r'(\d{4})[-_]?(\d{2})[-_]?(\d{2})', path)
    if date_match:
        year, month, day = date_match.groups()
        date_string = f"{year}-{month}-{day}"
    else:
        date_string = "2020-01-01"

    start_of_day_dt = pd.to_datetime(date_string)
    timestamp = start_of_day_dt + pd.to_timedelta(t, unit='s')
 
    prices = np.array(trades[1])
    volumes = np.array(trades[2])
    signs = np.array(trades[3])
 
    trades = pd.DataFrame({
        'timestamp': timestamp,
        'sign': signs,
        'quantity': volumes,
        'price': prices,
    })
    trades['day'] = trades['timestamp'].dt.date
    trades.sort_values('timestamp', inplace=True)
 
    # Daily normalisation factors
    daily_stats = trades.groupby('day').agg(
        DailySigma=('price', lambda x: (x.max() - x.min()) / x.iloc[0]),
        DailyVolume=('quantity', 'sum'),
    ).reset_index()
    trades = trades.merge(daily_stats, on='day', how='left')
 
    # Normalised price (only first/last per metaorder needed)
    trades['Mid'] = np.log(trades['price']) / trades['DailySigma']
    trades['Volume'] = trades['quantity'] / trades['DailyVolume']
 
    # Assign traders and build metaorder ids
    trades['trader'] = mapping_function(trades, nb_traders, kind, exponent)
    trades = trades.sort_values(['trader', 'timestamp']).reset_index(drop=True)
 
    trades['metaid'] = np.where(
        (trades['trader'] != trades['trader'].shift()) |
        (trades['sign'] != trades['sign'].shift()) |
        (trades['day'] != trades['day'].shift()),
        1, 0
    ).cumsum()
 
    # Aggregate: only what is needed
    agg = trades.groupby('metaid').agg(
        sign=('sign', 'first'),
        BeginMid=('Mid', 'first'),
        EndMid=('Mid', 'last'),
        MetaVolume=('Volume', 'sum'),
        NbChild=('trader', 'count'),
    ).reset_index(drop=True)
 
    agg['MetaImpact'] = (agg['EndMid'] - agg['BeginMid']) * agg['sign']
 
    return agg[['MetaVolume', 'MetaImpact', 'NbChild']]


# ============================================================================
#  MAPPING FUNCTION: Unified for all distribution types
# ============================================================================

def mapping_function(trades, nb_traders, kind='power', alpha=0.0):
    """
    Assign traders to trades based on the specified distribution.
    
    Parameters
    ----------
    trades : pd.DataFrame
        DataFrame containing trades (must have 'timestamp' and 'sign' columns)
    nb_traders : int
        Number of traders
    kind : str
        Type of distribution:
        - 'power': Zipf (deterministic) w(k) = k^(-alpha)
        - 'powerpareto': Pareto (stochastic) samples from Pareto(alpha)
        - 'powerscipy': PowerLaw scipy (stochastic) samples from scipy.stats.powerlaw(alpha)
        - 'powernb' / 'notebook': scipy.stats.powerlaw(int(alpha)) unsorted, single draw
        - 'uniform': Uniform (all traders equal weight)
    alpha : float
        Exponent for power-law distributions (default 0.0 → 1.5)
    
    Returns
    -------
    list
        List of trader names assigned to each trade
    """
    n = int(nb_traders)

    if kind in ('powernb', 'notebook'):
        a = int(alpha)
        if a < 1:
            raise ValueError("kind='powernb' richiede int(exponent) >= 1")
        key = (n, 'powernb', a)
        if key not in _POWERNB_WEIGHTS:
            raw_samples = sp_powerlaw.rvs(a, size=n)
            _POWERNB_WEIGHTS[key] = raw_samples / raw_samples.sum()
        probabilities = _POWERNB_WEIGHTS[key]
    else:
        if kind == 'power':
            # ====== ZIPF (Deterministic) ======
            shape = float(alpha) if float(alpha) > 0 else 1.5
            ranks = np.arange(1, n + 1)
            samples = ranks.astype(float) ** (-shape)   # w(k) = k^(-alpha)
            
        elif kind == 'powerpareto':
            # ====== PARETO (Stochastic) ======
            shape = float(alpha) if float(alpha) > 0 else 1.5
            samples = (np.random.pareto(shape, n) + 1)
            samples = np.sort(samples)[::-1]  # Sort descending
            
        elif kind == 'powerscipy':
            # ====== SCIPY POWERLAW (Stochastic) ======
            shape = float(alpha) if float(alpha) > 0 else 1.5
            samples = sp_powerlaw.rvs(shape, size=n)
            samples = np.sort(samples)[::-1]  # Sort descending
            
        elif kind == 'uniform':
            # ====== UNIFORM ======
            samples = np.ones(n)
        else:
            # Default to uniform
            samples = np.ones(n)

        probabilities = samples / samples.sum()
    
    # Sample traders based on probabilities
    trader_indices = np.arange(n)
    chosen_indices = np.random.choice(trader_indices, size=len(trades), p=probabilities)
    
    return [f"Trader {i+1}" for i in chosen_indices]


# ============================================================================
#  VERIFICATION FUNCTION: Unified for all distribution types
# ============================================================================

def verify_distributions(nb_traders=20, n_samples=500_000, kind='power', power_exponent=2.0):
    """
    Verify that mapping_function produces the expected distributions.
    
    Parameters
    ----------
    nb_traders : int
        Number of traders
    n_samples : int
        Number of trade assignments to draw
    kind : str
        Type of distribution: 'power', 'powerpareto', 'powerscipy', 'powernb', 'uniform'
    power_exponent : float
        Exponent α for power-law distributions
    """
    if kind in ('powernb', 'notebook'):
        reset_weights()

    dummy_trades = pd.DataFrame({
        'timestamp': range(n_samples),
        'sign': np.ones(n_samples)
    })
    labels = [f"Trader {i+1}" for i in range(nb_traders)]

    print(f"\n{'='*70}")
    print(f"DISTRIBUTION VERIFICATION: kind='{kind}'  |  α={power_exponent}  |  n={n_samples:,}")
    print(f"{'='*70}\n")

    # ================================================================ #
    #  1. UNIFORM (same for all distributions)                         #
    # ================================================================ #
    result_uniform = mapping_function(dummy_trades, nb_traders, 'uniform', 0.0)
    counts_uniform = np.array([result_uniform.count(l) for l in labels], dtype=float)
    shares_uniform = counts_uniform / counts_uniform.sum()

    expected_uniform = np.full(nb_traders, 1.0 / nb_traders)
    chi2_stat_u, chi2_p_u = chisquare(counts_uniform, f_exp=counts_uniform.sum() * expected_uniform)

    print("─" * 70)
    print("1. UNIFORM DISTRIBUTION (reference)")
    print("─" * 70)
    print(f"  χ² statistic    : {chi2_stat_u:.4f}")
    print(f"  p-value         : {chi2_p_u:.4f}")
    if chi2_p_u > 0.05:
        print("  ✓ Cannot reject uniformity (p > 0.05)")
    else:
        print("  ✗ Significant deviation from uniformity (p ≤ 0.05)")
    print(f"  Min share : {shares_uniform.min():.4f}  |  "
          f"Max share : {shares_uniform.max():.4f}  |  "
          f"Expected : {1/nb_traders:.4f}")

    # ================================================================ #
    #  2. POWER-LAW (varies by type)                                   #
    # ================================================================ #
    result_power = mapping_function(dummy_trades, nb_traders, kind, power_exponent)
    counts_power = np.array([result_power.count(l) for l in labels], dtype=float)
    shares_power = counts_power / counts_power.sum()

    observed_shares_sorted = np.sort(shares_power)[::-1]
    ranks = np.arange(1, nb_traders + 1)
    log_ranks = np.log(ranks)
    log_shares = np.log(observed_shares_sorted)
    slope, intercept = np.polyfit(log_ranks, log_shares, 1)
    ss_res = np.sum((log_shares - (slope * log_ranks + intercept)) ** 2)
    ss_tot = np.sum((log_shares - log_shares.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot

    print("\n" + "─" * 70)
    print(f"2. POWER-LAW DISTRIBUTION  (kind='{kind}')")
    print("─" * 70)

    if kind == 'power':
        zipf_weights = ranks.astype(float) ** (-power_exponent)
        theoretical_shares = zipf_weights / zipf_weights.sum()

        max_dev = np.abs(observed_shares_sorted - theoretical_shares).max()
        mean_dev = np.abs(observed_shares_sorted - theoretical_shares).mean()

        chi2_stat_pw, chi2_p_pw = chisquare(
            counts_power, f_exp=theoretical_shares * counts_power.sum()
        )

        print(f"  Distribution   : Zipf (DETERMINISTIC)")
        print(f"  Weights        : w(k) = k^(-α), exact by construction")
        print(f"  Log-log slope  : {slope:.6f}  (expected: {-power_exponent:.6f})")
        print(f"  Log-log R²     : {r2:.6f}")
        if abs(slope - (-power_exponent)) < 0.05 and r2 > 0.999:
            print("  ✓ Slope matches -α exactly and R² ≈ 1 (perfect power law)")
        else:
            print("  ✗ Slope or R² deviated — check implementation")
        print(f"  Max dev        : {max_dev:.6f}")
        print(f"  Mean dev       : {mean_dev:.6f}")
        print(f"  χ² p-value     : {chi2_p_pw:.4f}")
        if chi2_p_pw > 0.05:
            print("  ✓ Observed frequencies consistent with Zipf(α) (p > 0.05)")
        else:
            print("  ✗ Observed frequencies deviate from Zipf(α) — increase n_samples")

    elif kind == 'powerpareto':
        fit_alpha, fit_loc, fit_scale = sp_pareto.fit(observed_shares_sorted, floc=0)
        ks_stat, ks_p = kstest(
            observed_shares_sorted,
            lambda x: sp_pareto.cdf(x, fit_alpha, loc=fit_loc, scale=fit_scale)
        )

        print(f"  Distribution   : Pareto (STOCHASTIC)")
        print(f"  Sampler        : np.random.pareto(α)")
        print(f"  Fitted α (KS)  : {fit_alpha:.4f}  (input: {power_exponent:.4f})")
        print(f"  KS statistic   : {ks_stat:.4f}")
        print(f"  KS p-value     : {ks_p:.4f}")
        if ks_p > 0.05:
            print("  ✓ Cannot reject Pareto fit (p > 0.05)")
        else:
            print("  ✗ Significant deviation from Pareto (p ≤ 0.05)")
        print(f"  Log-log slope  : {slope:.4f}  (R² = {r2:.4f})")
        if r2 > 0.95:
            print("  ✓ Strong log-log linearity (R² > 0.95)")
        else:
            print("  ✗ Weak log-log linearity — distribution may not be power-law")

    elif kind in ('powerscipy', 'powernb', 'notebook'):
        alpha_used = int(power_exponent) if kind in ('powernb', 'notebook') else power_exponent
        weights_rescaled = observed_shares_sorted / observed_shares_sorted.max()
        fit_alpha, fit_loc, fit_scale = sp_powerlaw.fit(weights_rescaled, floc=0, fscale=1)
        ks_stat, ks_p = kstest(
            weights_rescaled,
            lambda x: sp_powerlaw.cdf(x, fit_alpha, loc=fit_loc, scale=fit_scale)
        )

        expected_mean = alpha_used / (alpha_used + 1)
        expected_var = alpha_used / ((alpha_used + 2) * (alpha_used + 1) ** 2)

        print(f"  Distribution   : scipy.stats.powerlaw ({kind})")
        print(f"  Sampler        : scipy.stats.powerlaw.rvs(α={alpha_used}) on [0,1]")
        print(f"  PDF            : f(x) = α·x^(α-1)")
        print(f"  Expected mean  : {expected_mean:.4f}  |  Observed: {weights_rescaled.mean():.4f}")
        print(f"  Expected var   : {expected_var:.6f}  |  Observed: {weights_rescaled.var():.6f}")
        print(f"  Fitted α (KS)  : {fit_alpha:.4f}  (input: {alpha_used})")
        print(f"  KS statistic   : {ks_stat:.4f}")
        print(f"  KS p-value     : {ks_p:.4f}")
        if ks_p > 0.05:
            print("  ✓ Cannot reject powerlaw fit (p > 0.05)")
        else:
            print("  ✗ Significant deviation from powerlaw(α) (p ≤ 0.05)")
        print(f"  Log-log slope  : {slope:.4f}  (R² = {r2:.4f})")
        if r2 > 0.90:
            print("  ✓ Strong log-log linearity (R² > 0.90)")
        else:
            print("  ✗ Weak log-log linearity")


if __name__ == "__main__":
    for k in ('power', 'powerpareto', 'powerscipy', 'powernb'):
        verify_distributions(nb_traders=20, n_samples=1_000_000, kind=k, power_exponent=2.0)