"""
verify_traded_volume.py
=======================
Verifica che methods.generate calcoli correttamente TradedVolume (e MetaVolume / NbChild)
su CSV sintetici di cui si conosce tutto.

Definizione attesa (indipendente dal codice di methods.py, calcolata a forza bruta):
    TradedVolume = somma dei volumi di TUTTI i trade di mercato (di chiunque) dal primo
                   all'ultimo figlio del metaordine, estremi inclusi, / DailyVolume
    DailyVolume  = somma dei volumi di tutti i trade del file (incluso l'ultimo, che poi
                   generate() scarta perche' EndMid non e' definito)

Due test:
  1) CASO A MANO (7 trade): i valori attesi sono scritti nel codice e verificabili a occhio;
  2) CASO CASUALE (n trade, 5 trader, seed fisso): atteso calcolato a forza bruta.

L'assegnazione dei trader e' fissata (monkeypatch di methods.mapping_function), cosi' i
metaordini sono noti a priori. Funziona sia su Windows sia su Linux (methods.py usa
'\\' nei path: qui pd.read_csv viene avvolto per normalizzarli).

Uso:  python verify_traded_volume.py          (nella cartella con methods.py)
"""
import os
import tempfile

import numpy as np
import pandas as pd

import methods

# ---------------------------------------------------------------------------
# Compatibilita' di path (methods.py costruisce f"{data_dir}\\{path}")
# ---------------------------------------------------------------------------
_orig_read_csv = pd.read_csv


def _read_csv(path, *a, **k):
    if isinstance(path, str):
        path = path.replace('\\', os.sep)
    return _orig_read_csv(path, *a, **k)


methods.pd.read_csv = _read_csv


def write_day(data_dir, fname, t, price, vol, sign):
    pd.DataFrame({0: t, 1: price, 2: vol, 3: sign}).to_csv(
        os.path.join(data_dir, fname), header=False, index=False)


def run_generate(data_dir, fname, traders_kept):
    """Esegue methods.generate con assegnazione dei trader fissata.
    traders_kept: trader dei trade tenuti (cioe' tutti tranne l'ultimo del file)."""
    methods.mapping_function = lambda trades, *a, **k: list(traders_kept)
    meta, sorted_trades = methods.generate(fname, nb_traders=0, kind='uniform',
                                           exponent=0.0, start_id=0, data_dir=data_dir)
    return meta, sorted_trades


def expected_metaorders(t, vol, sign, traders_kept):
    """Metaordini attesi, a forza bruta. Ritorna dict {t_primo_figlio: dict(...)}."""
    n = len(t)
    daily = vol.sum()                       # include l'ultimo trade (come in generate)
    m = n - 1                               # trade tenuti
    out = {}
    for tr in sorted(set(traders_kept)):
        idx = [i for i in range(m) if traders_kept[i] == tr]      # ordine temporale
        start = 0
        for k in range(1, len(idx) + 1):
            if k == len(idx) or sign[idx[k]] != sign[idx[k - 1]]:
                members = idx[start:k]
                i0, i1 = members[0], members[-1]
                out[float(t[i0])] = dict(
                    trader=tr,
                    nchild=len(members),
                    meta_vol=vol[members].sum() / daily,
                    traded_vol=vol[i0:i1 + 1].sum() / daily,      # TUTTI i trade tra i0 e i1
                )
                start = k
    return out


def compare(meta, sorted_trades, exp, t0_date, label):
    ok = True
    if len(meta) != len(exp):
        print(f"[{label}] FAIL: {len(meta)} metaordini trovati, {len(exp)} attesi")
        ok = False
    base = pd.Timestamp(t0_date)
    for _, r in meta.iterrows():
        key = (r['BeginTime'] - base).total_seconds()
        e = exp.get(key)
        if e is None:
            print(f"[{label}] FAIL: metaordine con BeginTime={key} non atteso")
            ok = False
            continue
        for col, ecol in (('TradedVolume', 'traded_vol'), ('MetaVolume', 'meta_vol'), ('NbChild', 'nchild')):
            if not np.isclose(r[col], e[ecol], rtol=1e-12, atol=1e-15):
                print(f"[{label}] FAIL {col} @t={key}: ottenuto {r[col]!r}, atteso {e[ecol]!r}")
                ok = False
        if r['TradedVolume'] < r['MetaVolume'] - 1e-15:
            print(f"[{label}] FAIL: TradedVolume < MetaVolume @t={key}")
            ok = False

    # in sorted_trades la colonna e' normalizzata: l'ultimo figlio deve valere 1, tutti <= 1
    last = sorted_trades.groupby('metaid')['TradedVolume'].last()
    if not np.allclose(last.to_numpy(), 1.0):
        print(f"[{label}] FAIL: in sorted_trades l'ultimo figlio non ha TradedVolume = 1")
        ok = False
    if (sorted_trades['TradedVolume'] > 1 + 1e-12).any():
        print(f"[{label}] FAIL: sorted_trades.TradedVolume > 1")
        ok = False

    print(f"[{label}] {'OK' if ok else 'FALLITO'}  ({len(meta)} metaordini controllati)")
    return ok


# ---------------------------------------------------------------------------
# Test 1: caso a mano
# ---------------------------------------------------------------------------
def test_hand(data_dir):
    #        idx  t    price  vol  sign trader
    rows = [(0, 1.0, 100.0, 10, +1, 'A'),
            (1, 2.0, 100.1, 20, +1, 'B'),
            (2, 3.0, 100.2, 30, +1, 'A'),
            (3, 4.0, 100.1, 40, -1, 'B'),
            (4, 5.0, 100.3, 50, +1, 'A'),
            (5, 6.0, 100.4, 60, -1, 'B'),
            (6, 7.0, 100.5, 70, +1, 'A')]     # ultimo trade: scartato da generate
    t, p, v, s, tr = (np.array(x) for x in zip(*[r[1:] for r in rows]))
    t, p, v, s = t.astype(float), p.astype(float), v.astype(float), s.astype(int)
    fname = '2020-01-02.csv'
    write_day(data_dir, fname, t, p, v, s)
    traders_kept = list(tr[:-1])

    meta, st = run_generate(data_dir, fname, traders_kept)

    # Valori attesi scritti a mano. DailyVolume = 10+20+30+40+50+60+70 = 280
    #  A: trade 0,2,4 (tutti +)      -> 1 metaordine, 3 figli
    #     MetaVolume   = (10+30+50)/280 = 90/280
    #     TradedVolume = (10+20+30+40+50)/280 = 150/280   (include i trade 1 e 3 di B)
    #  B: trade 1 (+)                -> metaordine da 1 figlio, TradedVolume = 20/280
    #  B: trade 3,5 (-,-)            -> 2 figli, MetaVolume = 100/280,
    #     TradedVolume = (40+50+60)/280 = 150/280      (include il trade 4 di A)
    hand = {1.0: (150 / 280, 90 / 280, 3),
            2.0: (20 / 280, 20 / 280, 1),
            4.0: (150 / 280, 100 / 280, 2)}
    ok = True
    base = pd.Timestamp('2020-01-02')
    for _, r in meta.iterrows():
        key = (r['BeginTime'] - base).total_seconds()
        tv, mv, nc = hand[key]
        good = (np.isclose(r['TradedVolume'], tv) and np.isclose(r['MetaVolume'], mv)
                and r['NbChild'] == nc)
        print(f"  t={key:.0f} {r['trader']}: TradedVolume={r['TradedVolume']*280:.0f}/280 "
              f"(atteso {tv*280:.0f}/280)  MetaVolume={r['MetaVolume']*280:.0f}/280 "
              f"(atteso {mv*280:.0f}/280)  NbChild={r['NbChild']} (atteso {nc})  "
              f"{'ok' if good else 'ERRORE'}")
        ok &= bool(good)
    ok &= len(meta) == len(hand)
    exp = expected_metaorders(t, v, s, traders_kept)       # controllo anche la forza bruta
    ok &= compare(meta, st, exp, '2020-01-02', 'a mano')
    return ok


# ---------------------------------------------------------------------------
# Test 2: caso casuale
# ---------------------------------------------------------------------------
def test_random(data_dir, n=3000, n_traders=5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.integers(1, 5, size=n)).astype(float)      # timestamp distinti, crescenti
    price = 100 + np.cumsum(rng.normal(0, 0.01, size=n))
    vol = rng.integers(1, 100, size=n).astype(float)
    sign = rng.choice([-1, 1], size=n)
    traders_kept = [f'T{k}' for k in rng.integers(0, n_traders, size=n - 1)]
    fname = '2020-03-04.csv'
    write_day(data_dir, fname, t, price, vol, sign)

    meta, st = run_generate(data_dir, fname, traders_kept)
    exp = expected_metaorders(t, vol, sign, traders_kept)
    return compare(meta, st, exp, '2020-03-04', f'casuale n={n}')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        r1 = test_hand(d)
        r2 = test_random(d)
    print('\nTUTTO OK' if (r1 and r2) else '\nCI SONO ERRORI')