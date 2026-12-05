"""
impact_volume_duration.py
=========================
Replica la figura "I(Q)/sigma_D vs Q/V_D per classi di durata del metaordine", dove la
DURATA e' il volume di mercato (di tutti i trader) scambiato dall'inizio alla fine
dell'esecuzione del metaordine, cioe' TradedVolume * DailyVolume.

Normalizzazioni (identiche a methods.generate, quindi a impact_volume_curve.py):
  Q / V_D        = MetaVolume
  I(Q) / sigma_D = MetaImpact      (BeginMid/EndMid sono gia' log(prezzo) / sigma_giornaliero)
  durata         = TradedVolume * DailyVolume
                   = volume di mercato (tutti i trader) scambiato durante l'esecuzione del
                     metaordine, in unita' assolute (quelle della colonna quantity dei dati)

Per ogni classe di durata:
  1) si tengono i metaordini con |durata - target| <= TOL * target;
  2) si binna MetaVolume in bin logaritmici, e per ogni bin si calcolano <Q> e <I>;
  3) si disegnano i punti con <I> > 0 e almeno MIN_COUNT campioni.
Linea tratteggiata: y = 0.8 sqrt(x).

Le etichette della legenda sono i target di durata (in unita' assolute di volume).
Con DURATION_TARGETS = None le classi vengono scelte automaticamente (quantili
log-spaziati della durata).

Uso:  python impact_volume_duration.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURAZIONE (stessa logica di impact_volume_curve.py)
# ==========================================
model = ''      # '' per i dati reali
algorithm = 'maitrier'             # 'maitrier' | 'lmf'
nb_traders = 20
kind = 'uniform'                     # 'uniform' | 'power'
exponent = 2.0
min_nb_child = 1                   # tieni i metaordini con NbChild > min_nb_child
CSV_PATH = None                    # se impostato, ignora la costruzione del path qui sopra

DURATION_TARGETS = [50, 70, 100, 200, 500, 800, 1000]   # durata = TradedVolume * DailyVolume; None = automatica
N_CLASSES_AUTO = 7                 # classi se DURATION_TARGETS e' None
TOL = 0.10                         # tolleranza relativa sulla durata della classe
N_BINS = 51                        # edge dei bin logaritmici in Q
MIN_COUNT = 5                      # campioni minimi per bin
PREF = 1.0                         # pendenza di riferimento: y = PREF * sqrt(x)

XLIM = (1e-6, 1e-2)
YLIM = (1e-3, 1e-1)

plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'legend.title_fontsize': 12,
})


# ==========================================
# CARICAMENTO DATI
# ==========================================
def build_path():
    if CSV_PATH is not None:
        return CSV_PATH
    d = 'meta' + (f'_{model}' if model != '' else '')
    if algorithm == 'lmf':
        conf = 'lmf'
    elif nb_traders == 1:
        conf = f'{nb_traders}'
    elif kind == 'uniform':
        conf = f'{nb_traders}_{kind}'
    else:
        conf = f'{nb_traders}_{kind}_{exponent}'
    return os.path.join('database', d, f'meta_{conf}.csv')


def load_meta(path):
    df = pd.read_csv(path, usecols=['MetaVolume', 'TradedVolume', 'DailyVolume', 'MetaImpact', 'NbChild'])
    df['Duration'] = df['TradedVolume'] * df['DailyVolume']      # volume di mercato scambiato, in unita' assolute
    df = df[(df['MetaVolume'] > 0) & (df['Duration'] > 0) & (df['NbChild'] > min_nb_child)]
    return df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def choose_targets(df):
    """Target delle classi di durata (unita' assolute di volume)."""
    if DURATION_TARGETS is not None:
        return np.asarray(DURATION_TARGETS, dtype=float)
    q = np.quantile(df['Duration'], [0.05, 0.95])
    return np.geomspace(q[0], q[1], N_CLASSES_AUTO)


def binned_curve(sub):
    """<Q>, <I> in bin log-spaziati di MetaVolume, solo bin con <I> > 0 e abbastanza campioni."""
    q = sub['MetaVolume'].to_numpy()
    if len(q) < MIN_COUNT or q.min() == q.max():
        return np.array([]), np.array([])
    bins = np.logspace(np.log10(q.min()), np.log10(q.max()), N_BINS)
    g = sub.groupby(pd.cut(sub['MetaVolume'], bins=bins, include_lowest=True), observed=True).agg(
        Q=('MetaVolume', 'mean'), I=('MetaImpact', 'mean'), n=('MetaImpact', 'size'))
    g = g[(g['n'] >= MIN_COUNT) & (g['I'] > 0)]
    return g['Q'].to_numpy(), g['I'].to_numpy()


# ==========================================
# FIGURA
# ==========================================
def main():
    path = build_path()
    df = load_meta(path)
    targets = choose_targets(df)
    print(f'{path}: {len(df)} metaordini; durata in [{df.Duration.min():.3g}, {df.Duration.max():.3g}] (TradedVolume * DailyVolume)')

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    colors = plt.get_cmap('tab10').colors

    for k, tv in enumerate(targets):
        sub = df[np.abs(df['Duration'] - tv) <= TOL * tv]
        x, y = binned_curve(sub)
        label = f'{tv:.3g}'
        print(f'  durata {label:>6} (durata = {tv:.3g}): {len(sub):6d} metaordini, {len(x):2d} punti')
        if len(x) == 0:
            ax.plot([], [], 'o', color=colors[k % len(colors)], label=label)   # voce in legenda comunque
            continue
        ax.plot(x, y, linestyle='', marker='o', markersize=5, color=colors[k % len(colors)], label=label)

    xr = np.logspace(np.log10(XLIM[0]), np.log10(XLIM[1]), 100)
    print(PREF)
    ax.plot(xr, PREF * np.sqrt(xr), 'k--', linewidth=1.5, label=rf'$y={PREF:g}\sqrt{{x}}$')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xlabel(r'$Q/V_D$')
    ax.set_ylabel(r'$I(Q)/\sigma_D$')
    ax.legend(title='MetaOrder Duration', loc='lower right', frameon=True, framealpha=0.9)
    plt.tight_layout()

    out_dir = os.path.join('images', 'impact_volume_curve')
    os.makedirs(out_dir, exist_ok=True)
    name = (model + '_' if model else '') + 'duration_traded_volume_abs.png'
    out = os.path.join(out_dir, name)
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Salvato: {out}')


if __name__ == '__main__':
    main()