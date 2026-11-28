"""
METHODS_M  (approccio del notebook Demo_meta_proxy)
===================================================

Stessa interfaccia di methods.py, ma i metaordini sono costruiti come nel notebook di
"Generating realistic metaorders from trade data":

  1. trade ordinati per tempo; BeginMid = log(prezzo) / sigma_giornaliero,
     Volume = quantity / DailyVolume;
  2. a ogni trade e' assegnato un trader (mapping_function);
  3. i trade sono ordinati per (trader, timestamp) e un metaordine e' una sequenza di
     trade consecutivi dello stesso trader, con lo stesso segno, nello stesso giorno;
  4. DIFFERENZA CHIAVE rispetto a methods.py: EndMid e EndTime sono calcolati DOPO
     l'ordinamento per trader (shift(-1) sul DataFrame ordinato per trader):
         EndMid  = BeginMid  del trade successivo DELLO STESSO TRADER
         EndTime = timestamp del trade successivo DELLO STESSO TRADER
     (in methods.py sono il prezzo / il tempo del trade di mercato successivo).
     Di conseguenza l'impatto e la durata arrivano fino a quando il trader torna a operare.
  5. l'ultima riga del DataFrame ordinato per trader e' scartata (EndMid indefinito).

Artefatto del notebook (replicato): per l'ULTIMO metaordine di ogni trader (e ogni giorno)
la riga successiva appartiene a un altro trader / a un altro giorno, quindi EndMid/EndTime
non hanno significato (la durata puo' essere negativa). La colonna 'Boundary' li segnala;
drop_boundary=True li elimina.

Colonne di metaorders_agg (compatibili con impact_volume_curve.py):
  metaid, sign, BeginMid, EndMid, trader, BeginTime, EndTime, MetaVolume, DailyVolume,
  BeginTransactionTime, EndTransactionTime, ExecEndTransactionTime, NbChild, Boundary,
  TradedVolume, TradedVolumeExec, MetaDuration, MetaImpact, Ratio

  MetaVolume        sum(quantity)/DailyVolume dei figli                  (Q / V_D)
  MetaImpact        (EndMid - BeginMid) * segno                          (I / sigma_D)
  MetaDuration      EndTime - BeginTime in secondi (come nel notebook)
  TradedVolume      volume di MERCATO (tutti i trader) / DailyVolume tra l'inizio del primo
                    figlio e EndTime (cioe' la stessa finestra di MetaImpact e MetaDuration)
  TradedVolumeExec  volume di mercato / DailyVolume dall'inizio del primo figlio alla fine
                    dell'ultimo figlio (come TradedVolume di methods.py)
  EndTransactionTime / ExecEndTransactionTime: tempo di transazione (volume cumulato di
  mercato nel giorno, normalizzato) a EndTime / alla fine dell'ultimo figlio.

Distribuzioni dei trader (kind):
  'uniform'      pesi uguali ('homogeneous' del notebook)
  'power'        Zipf deterministico w(k) = k^-alpha                    (come methods.py)
  'powerpareto'  Pareto(alpha), pesi ordinati                           (come methods.py)
  'powerscipy'   scipy.stats.powerlaw(alpha), pesi ordinati             (come methods.py)
  'powernb'      come il notebook: powerlaw.rvs(int(alpha), size=N)     (alpha TRONCATO a intero)
persist_weights=True: i pesi sono estratti una sola volta (per ogni (N, kind, alpha)) e riusati
nelle chiamate successive, come nel notebook dove la partizione e' fatta su tutto il dataset.
reset_weights() li azzera.
"""
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import powerlaw as sp_powerlaw, pareto as sp_pareto, chisquare

_DATE_RE = re.compile(r'(\d{4})[-_]?(\d{2})[-_]?(\d{2})')
_WEIGHTS = {}


# ============================================================================
#  MAPPING FUNCTION
# ============================================================================
def reset_weights():
    """Azzera i pesi dei trader memorizzati da persist_weights=True."""
    _WEIGHTS.clear()


def _trader_weights(nb_traders, kind, alpha):
    n = int(nb_traders)
    if kind == 'power':
        shape = float(alpha) if float(alpha) > 0 else 1.5
        samples = np.arange(1, n + 1, dtype=float) ** (-shape)
    elif kind == 'powerpareto':
        shape = float(alpha) if float(alpha) > 0 else 1.5
        samples = np.sort(np.random.pareto(shape, n) + 1)[::-1]
    elif kind == 'powerscipy':
        shape = float(alpha) if float(alpha) > 0 else 1.5
        samples = np.sort(sp_powerlaw.rvs(shape, size=n))[::-1]
    elif kind in ('powernb', 'notebook'):
        a = int(alpha)                                   # come nel notebook: int(alpha)
        if a < 1:
            raise ValueError("kind='powernb' richiede int(exponent) >= 1")
        samples = sp_powerlaw.rvs(a, size=n)
    else:                                                # 'uniform' / 'homogeneous' / altro
        samples = np.ones(n)
    return samples / samples.sum()


def mapping_function(trades, nb_traders, kind='power', alpha=0.0, persist=False):
    """Assegna un trader a ogni trade. Ritorna un array di etichette 'Trader k'."""
    n = int(nb_traders)
    key = (n, kind, float(alpha))
    if persist and key in _WEIGHTS:
        p = _WEIGHTS[key]
    else:
        p = _trader_weights(n, kind, alpha)
        if persist:
            _WEIGHTS[key] = p
    idx = np.random.choice(n, size=len(trades), p=p)
    labels = np.array([f"Trader {i + 1}" for i in range(n)])
    return labels[idx]


# ============================================================================
#  CORE
# ============================================================================
def _prepare(path, nb_traders, kind, exponent, start_id, data_dir, persist_weights):
    """Legge un giorno e ritorna i trade ordinati per (trader, timestamp) con EndMid/EndTime
    presi dal trade successivo dello stesso trader (come nel notebook), senza l'ultima riga."""
    raw = pd.read_csv(os.path.join(data_dir, path), header=None, usecols=[0, 1, 2, 3])
    m = _DATE_RE.search(path)
    date_string = '-'.join(m.groups()) if m else '2020-01-01'

    df = pd.DataFrame({
        'timestamp': pd.to_datetime(date_string) + pd.to_timedelta(raw[0].to_numpy(float), unit='s'),
        'sign': raw[3].to_numpy(),
        'quantity': raw[2].to_numpy(float),
        'price': raw[1].to_numpy(float),
        'tidx': np.arange(len(raw)),                     # ordine nel file: spareggio per timestamp uguali
    })
    df['day'] = df['timestamp'].dt.date
    df = df.sort_values(['timestamp', 'tidx']).reset_index(drop=True)

    # normalizzazioni giornaliere (come nel notebook e in methods.py)
    g = df.groupby('day')['price']
    daily_sigma = (g.transform('max') - g.transform('min')) / g.transform('first')
    df['DailyVolume'] = df.groupby('day')['quantity'].transform('sum')
    df['BeginMid'] = np.log(df['price']) / daily_sigma
    df['Volume'] = df['quantity'] / df['DailyVolume']
    df['EndTransactionTime'] = df.groupby('day')['Volume'].cumsum()      # volume di mercato cumulato nel giorno
    df['BeginTransactionTime'] = df['EndTransactionTime'] - df['Volume']

    df['trader'] = mapping_function(df, nb_traders, kind, exponent, persist=persist_weights)

    s = df.sort_values(['trader', 'timestamp', 'tidx']).reset_index(drop=True)
    new_meta = ((s['trader'] != s['trader'].shift()) |
                (s['sign'] != s['sign'].shift()) |
                (s['day'] != s['day'].shift()))
    s['metaid'] = new_meta.cumsum().to_numpy() + start_id

    # --- come nel notebook: shift DOPO l'ordinamento per trader ---
    s['EndMid'] = s['BeginMid'].shift(-1)
    s['EndTime'] = s['timestamp'].shift(-1)
    s['NextBeginTT'] = s['BeginTransactionTime'].shift(-1)
    s['Boundary'] = (s['trader'].shift(-1) != s['trader']) | (s['day'].shift(-1) != s['day'])
    return s.iloc[:-1].copy()                            # l'ultima riga ha EndMid indefinito (dropna del notebook)


def _aggregate(s):
    agg = s.groupby('metaid').agg(
        sign=('sign', 'first'),
        BeginMid=('BeginMid', 'first'),
        EndMid=('EndMid', 'last'),
        trader=('trader', 'first'),
        BeginTime=('timestamp', 'first'),
        EndTime=('EndTime', 'last'),
        MetaVolume=('Volume', 'sum'),
        DailyVolume=('DailyVolume', 'first'),
        BeginTransactionTime=('BeginTransactionTime', 'first'),
        EndTransactionTime=('NextBeginTT', 'last'),
        ExecEndTransactionTime=('EndTransactionTime', 'last'),
        NbChild=('Volume', 'size'),
        Boundary=('Boundary', 'last'),
    ).reset_index()
    agg['TradedVolume'] = agg['EndTransactionTime'] - agg['BeginTransactionTime']
    agg['TradedVolumeExec'] = agg['ExecEndTransactionTime'] - agg['BeginTransactionTime']
    agg['MetaDuration'] = (agg['EndTime'] - agg['BeginTime']).dt.total_seconds()
    agg['MetaImpact'] = (agg['EndMid'] - agg['BeginMid']) * agg['sign']
    agg['Ratio'] = agg['MetaImpact'] / np.sqrt(agg['MetaVolume'])
    return agg


# ============================================================================
#  generate() e generate_slim()
# ============================================================================
def generate(path, nb_traders, kind, exponent, start_id=0, data_dir=os.path.join('database', 'data'),
             persist_weights=False, drop_boundary=False):
    """
    Metaordini con l'approccio del notebook.

    Parameters
    ----------
    path : str            file CSV del giorno (tempo [s], prezzo, volume, segno), relativo a data_dir
    nb_traders, kind, exponent : vedi mapping_function
    start_id : int        offset degli id (metaid = start_id + 1, + 2, ...)
    persist_weights : bool  pesi dei trader estratti una volta e riusati (come nel notebook)
    drop_boundary : bool  elimina i metaordini il cui "trade successivo del trader" e' di un altro
                          trader / giorno (EndMid, EndTime non significativi)

    Returns
    -------
    metaorders_agg : DataFrame   una riga per metaordine (tutte le lunghezze: filtrare NbChild >= 2
                                 per ottenere il NbChild > 1 del notebook)
    sorted_trades  : DataFrame   trade ordinati per (trader, tempo) con le feature parziali:
                                 PartialVolume, PartialImpact (fino a EndMid del trade), ElapsedTime,
                                 TradedVolume (non normalizzato: fino al trade successivo del trader),
                                 NbChild, MetaVolume, MetaDuration, Ratio
    """
    s = _prepare(path, nb_traders, kind, exponent, start_id, data_dir, persist_weights)
    agg = _aggregate(s)
    if drop_boundary:
        agg = agg[~agg['Boundary']].reset_index(drop=True)
        s = s[s['metaid'].isin(agg['metaid'])].copy()

    g = s.groupby('metaid')
    s['PartialVolume'] = g['Volume'].cumsum()
    s['PartialImpact'] = (s['EndMid'] - g['BeginMid'].transform('first')) * s['sign']
    s['ElapsedTime'] = (s['timestamp'] - g['timestamp'].transform('first')).dt.total_seconds()
    s['TradedVolume'] = s['NextBeginTT'] - g['BeginTransactionTime'].transform('first')
    s['NbChild'] = g['Volume'].transform('size')
    s['MetaVolume'] = g['Volume'].transform('sum')
    s['MetaDuration'] = s['metaid'].map(agg.set_index('metaid')['MetaDuration'])
    s['Ratio'] = s['PartialImpact'] / np.sqrt(s['MetaVolume'])
    return agg, s


def generate_slim(path, nb_traders, kind, exponent, data_dir=os.path.join('database', 'data'),
                  persist_weights=False, drop_boundary=False):
    """Versione leggera: solo MetaVolume, MetaImpact, NbChild (nessuna feature parziale)."""
    s = _prepare(path, nb_traders, kind, exponent, 0, data_dir, persist_weights)
    agg = _aggregate(s)
    if drop_boundary:
        agg = agg[~agg['Boundary']]
    return agg[['MetaVolume', 'MetaImpact', 'NbChild']].reset_index(drop=True)


# ============================================================================
#  VERIFICA DELLE DISTRIBUZIONI (solo testo, nessun grafico)
# ============================================================================
def verify_distributions(nb_traders=20, n_samples=1_000_000, kind='power', power_exponent=2.0):
    """Verifica che mapping_function assegni i trade con le frequenze attese: chi^2 tra i conteggi
    osservati e i pesi usati (per 'power' anche contro Zipf teorico e pendenza log-log)."""
    dummy = pd.DataFrame({'x': np.zeros(n_samples)})
    labels = [f"Trader {i + 1}" for i in range(nb_traders)]
    print(f"\nVERIFICA kind='{kind}'  N={nb_traders}  alpha={power_exponent}  n={n_samples:,}")

    reset_weights()
    res = mapping_function(dummy, nb_traders, kind, power_exponent, persist=True)
    p = _WEIGHTS[(int(nb_traders), kind, float(power_exponent))]
    counts = np.array([(res == l).sum() for l in labels], dtype=float)
    chi2, pval = chisquare(counts, f_exp=p * counts.sum())
    print(f"  chi2 conteggi vs pesi usati: p = {pval:.4f}  ({'OK' if pval > 0.01 else 'DEVIA'})")

    if kind == 'power':
        zipf = np.arange(1, nb_traders + 1, dtype=float) ** (-float(power_exponent))
        zipf /= zipf.sum()
        print(f"  Zipf teorico: max |p - zipf| = {np.abs(p - zipf).max():.2e}")
        slope = np.polyfit(np.log(np.arange(1, nb_traders + 1)), np.log(np.sort(counts / counts.sum())[::-1]), 1)[0]
        print(f"  pendenza log-log quota/rango: {slope:.3f} (attesa {-float(power_exponent):.3f})")
    if kind in ('powernb', 'notebook'):
        print(f"  exponent effettivo (int): {int(power_exponent)}")
    print(f"  quota max {p.max():.3f}  quota min {p.min():.3f}  (uniforme: {1 / nb_traders:.3f})")
    return p


if __name__ == '__main__':
    for k in ('uniform', 'power', 'powernb', 'powerscipy'):
        verify_distributions(nb_traders=20, n_samples=1_000_000, kind=k, power_exponent=2.0)