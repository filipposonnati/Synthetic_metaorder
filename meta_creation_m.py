"""
meta_creation_m.py
==================
Come meta_creation.py, ma con methods_m (approccio del notebook: EndMid / EndTime = trade
successivo DELLO STESSO TRADER). Legge i giorni da database/data[_model] e scrive il CSV in
database/meta_m[_model]/, con lo stesso nome file di meta_creation.py (meta_<conf>.csv).

Per leggerlo con impact_volume_curve.py: model = 'm_<model>' (o 'm' se model = ''), e kind
uguale a quello usato qui (es. 'powernb').

Uso:  python meta_creation_m.py
      python meta_creation_m.py model=tim_0.0 nb_traders=10 kind=powernb exponent=2.5
"""
import gc
import os
import sys
from os import listdir

import numpy as np

import methods_m

model = ''                 # '' = dati reali (database/data); altrimenti database/data_<model>
iterations = 1             # ripetizioni per giorno (nuova assegnazione casuale dei trader a ogni iterazione)
n_filter = 2               # tiene i metaordini con NbChild >= n_filter (il notebook tiene NbChild > 1)

nb_traders = 20
kind = 'powerpareto'           # 'uniform' | 'power' (Zipf) | 'powerpareto' | 'powerscipy' | 'powernb' (come il notebook)
exponent = 2.0             # con 'powernb' viene troncato a intero, come nel notebook

persist_weights = True     # True: pesi dei trader estratti una sola volta per tutto il dataset (notebook)
drop_boundary = False      # True: elimina i metaordini il cui "trade successivo" e' di un altro trader / giorno

for arg in sys.argv[1:]:   # override da riga di comando: chiave=valore
    k, v = arg.split('=', 1)
    cur = globals()[k]
    globals()[k] = (v.lower() in ('1', 'true', 'yes')) if isinstance(cur, bool) else type(cur)(v)

data_dir = os.path.join('database', 'data' + (f'_{model}' if model != '' else ''))
meta_dir = os.path.join('database', 'meta_m' + (f'_{model}' if model != '' else ''))
os.makedirs(meta_dir, exist_ok=True)

paths = np.array(sorted(listdir(data_dir)))

if nb_traders == 1:
    filename = f'meta_{nb_traders}'
elif kind == 'uniform':
    filename = f'meta_{nb_traders}_{kind}'
else:
    filename = f'meta_{nb_traders}_{kind}_{exponent}'
if n_filter > 2:
    filename += f'_{n_filter}'
if drop_boundary:
    filename += '_dropb'
filename += '.csv'

file_path = os.path.join(meta_dir, filename)
print(file_path)

if os.path.exists(file_path):
    print(f"Skipping configuration ({nb_traders}, {kind}, {exponent}) — {filename} already exists.")
    raise SystemExit

if persist_weights:
    methods_m.reset_weights()

l = 0
first = True

for path in paths:
    print(path)
    for it in range(iterations):
        meta, _ = methods_m.generate(path, nb_traders, kind, exponent, l, data_dir,
                                     persist_weights=persist_weights, drop_boundary=drop_boundary)
        l += len(meta)                                   # metaid univoci tra giorni (prima del filtro)
        meta = meta[meta['NbChild'] >= n_filter]

        meta.to_csv(file_path, mode='a', index=False, header=first)
        first = False

        del meta, _
        gc.collect()