"""
meta_creation_lmf.py
====================
Variante di meta_creation.py per i dati sintetici generati da lmf_synthetic_market.py.

Invece di assegnare i trade a trader fittizi (methods.mapping_function), i metaordini
vengono ricostruiti dall'id LMF salvato nella quinta colonna dei CSV:
    tempo [s], prezzo, volume, segno, id metaordine LMF

Le grandezze sono calcolate esattamente come in methods.generate (stessa normalizzazione
giornaliera, stesso EndMid = BeginMid del trade successivo in ordine temporale, stesso
trade finale scartato) e il file di output ha le stesse colonne di meta_creation.py:

  metaid, sign, BeginMid, EndMid, trader, BeginTime, EndTime, MetaVolume, TradedVolume,
  DailyVolume, BeginTransactionTime, EndTransactionTime, NbChild, MetaImpact, Ratio

Differenze rispetto a meta_creation.py:
  - 'trader' vale "LMF", "LMF_Slow", "LMF_Fast" o "LMF_Noise" a seconda dei dati;
  - i trade di rumore (id = -1) non appartengono a nessun metaordine e sono esclusi
    (include_noise=True li tratta come metaordini da un solo trade);
  - il campionamento e' deterministico, quindi non servono le iterazioni;
  - metaid e' univoco su tutti i giorni.
"""
import os
import re
import gc

import numpy as np
import pandas as pd

OUT_COLUMNS = ['metaid', 'sign', 'BeginMid', 'EndMid', 'trader', 'BeginTime', 'EndTime',
               'MetaVolume', 'TradedVolume', 'DailyVolume', 'BeginTransactionTime',
               'EndTransactionTime', 'NbChild', 'MetaImpact', 'Ratio']


def generate_lmf(path, data_dir, start_id=0, include_noise=False, only_slow=False):
    trades = pd.read_csv(os.path.join(data_dir, path), header=None)
    if trades.shape[1] < 5:
        raise ValueError(f"{path}: manca la colonna con l'id del metaordine LMF")

    has_origin = trades.shape[1] >= 6

    date_match = re.search(r'(\d{4})[-_]?(\d{2})[-_]?(\d{2})', path)
    date_string = "-".join(date_match.groups()) if date_match else "2020-01-01"
    timestamp = pd.to_datetime(date_string) + pd.to_timedelta(np.array(trades[0]), unit='s')

    df = pd.DataFrame({
        'timestamp': timestamp,
        'sign': np.array(trades[3]),
        'quantity': np.array(trades[2]),
        'price': np.array(trades[1]),
        'lmf_id': np.array(trades[4]).astype(np.int64),
    })

    if has_origin:
        origin = np.array(trades[5]).astype(np.int8)
        trader_mapping = {0: 'LMF_Noise', 1: 'LMF_Fast', 2: 'LMF_Slow', 3: 'LMF_Herding'}
        df['trader'] = np.vectorize(trader_mapping.get)(origin, 'LMF')
    else:
        df['trader'] = 'LMF'

    # NOTA: Il filtro early 'if only_slow:' è stato RIMOSSO da qui per 
    # preservare il calcolo corretto del volume di mercato sull'intero dataset.

    df['day'] = df['timestamp'].dt.date
    df = df.sort_values('timestamp', kind='stable').reset_index(drop=True)

    if len(df) == 0:
        return pd.DataFrame(columns=OUT_COLUMNS)

    # 1. Normalizzazioni giornaliere calcolate SUL MERCATO INTERO
    gp = df.groupby('day')['price']
    daily_sigma = (gp.transform('max') - gp.transform('min')) / gp.transform('first')
    df['DailyVolume'] = df.groupby('day')['quantity'].transform('sum')
    df['BeginMid'] = np.log(df['price']) / daily_sigma
    df['EndMid'] = df['BeginMid'].shift(-1)

    df = df.iloc[:-1].copy()

    if len(df) == 0:
        return pd.DataFrame(columns=OUT_COLUMNS)

    df['Volume'] = df['quantity'] / df['DailyVolume']
    df['EndTransactionTime'] = df.groupby('day')['Volume'].cumsum()
    df['BeginTransactionTime'] = df['EndTransactionTime'] - df['Volume']
    df['BeginTime'] = df['timestamp']
    df['EndTime'] = df['timestamp']

    noise = (df['lmf_id'] < 0).to_numpy()
    key = df['lmf_id'].to_numpy().copy()
    if include_noise:
        key[noise] = key.max() + 1 + np.arange(noise.sum())
        df['key'] = key
    else:
        df['key'] = key
        df = df[~noise]

    if len(df) == 0:
        return pd.DataFrame(columns=OUT_COLUMNS)

    df = df.sort_values('key', kind='stable')
    df['metaid'] = df.groupby('key').ngroup() + 1 + start_id

    g = df.groupby('metaid')
    start_t = g['BeginTransactionTime'].transform('first')
    df['TradedVolume'] = df['EndTransactionTime'] - start_t

    metaorders_agg = df.groupby('metaid').agg({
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
        'EndTransactionTime': 'last',
    }).reset_index()

    nb_child = df.groupby('metaid').size().reset_index(name='NbChild')
    metaorders_agg = metaorders_agg.merge(nb_child, on='metaid')

    metaorders_agg['MetaImpact'] = (metaorders_agg['EndMid'] - metaorders_agg['BeginMid']) \
        * metaorders_agg['sign']
    metaorders_agg = metaorders_agg.rename(columns={'Volume': 'MetaVolume'})
    metaorders_agg['Ratio'] = metaorders_agg['MetaImpact'] / np.sqrt(metaorders_agg['MetaVolume'])

    # 2. FILTRAGGIO FINALE: Se richiesto, selezioniamo solo i metaordini slow alla fine!
    if only_slow and 'LMF_Slow' in metaorders_agg['trader'].values:
        metaorders_agg = metaorders_agg[metaorders_agg['trader'] == 'LMF_Slow'].copy()

    return metaorders_agg[OUT_COLUMNS]


if __name__ == '__main__':
    #model = 'lmf_mix_emp_tim_param_0.3'
    model = 'lmf_mix_lam_emp_tim_param_0.3'
    n_filter = 2              # tiene i metaordini con NbChild >= n_filter
    include_noise = False     # True: i trade di rumore (id -1) diventano metaordini da 1 trade
    only_slow = False          # True: considera solo i metaordini slow (filtra i fast)

    data_dir = 'database\\data'
    if model != "":
        data_dir = data_dir + "_" + model

    meta_dir = 'database\\meta'
    if model != "":
        meta_dir = meta_dir + "_" + model

    if not os.path.exists(meta_dir):
        os.makedirs(meta_dir)

    paths = np.array(sorted(os.listdir(data_dir)))

    # Gestione dinamica del nome file in base alla configurazione
    filename = 'meta_lmf'
    if only_slow:
        filename = filename + '_slow'
    if n_filter > 2:
        filename = filename + f'_{n_filter}'
    filename = filename + '.csv'

    file_path = os.path.join(meta_dir, filename)

    # Skip se il file di output esiste gia'
    if os.path.exists(file_path):
        print(f"Skipping — {filename} already exists.")
        exit()

    print(f'LMF metaorders from ids (only_slow = {only_slow})')

    l = 0
    first = True

    for path in paths:
        print(path)
        meta = generate_lmf(path, data_dir, start_id=l, include_noise=include_noise, only_slow=only_slow)
        l += len(meta)                          # metaid univoci tra giorni (prima del filtro)
        meta = meta[meta['NbChild'] >= n_filter]

        if len(meta) > 0:
            meta.to_csv(file_path, mode='a', index=False, header=first)
            first = False

        del meta
        gc.collect()