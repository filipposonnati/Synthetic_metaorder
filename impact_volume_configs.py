import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

def power_law(x, a, delta):
    return a * x**delta

plt.rcParams.update({
    'font.size': 12,             # Dimensione base per tutto il testo
    'axes.titlesize': 20,        # Titolo
    'axes.labelsize': 16,        # Etichette assi
    'xtick.labelsize': 12,       # Numeri asse X
    'ytick.labelsize': 12,       # Numeri asse Y
    'legend.fontsize': 14,       # Legenda
    'legend.title_fontsize': 15  # Titolo legenda
})

model = ""

dir = 'database\\meta'
if model != "":
    dir = dir + "_" + model

# Tuple: (file_csv, label_in_legenda, marker)
configs = [
    ("meta_1.csv", "(1)", "."),
    ("meta_4_power_2.0.csv", "(4 power 2.0)", "."),
    ("meta_4_uniform.csv", "(4 uniform)", "."),
    ("meta_20_power_4.0.csv", "(20 power 4.0)", "."),
    ("meta_20_power_2.0.csv", "(20 power 2.0)", "."),
    ("meta_20_uniform.csv", "(20 uniform)", "."),
]

fig = plt.figure(figsize=(8, 6))

cmap = plt.get_cmap('tab10')

image_name = 'impact_volume_curve'
if model != "":
    image_name = image_name + "_" + model

for i, (path, label, marker) in enumerate(configs):
    synthetic_meta = pd.read_csv(
        f'{dir}\\{path}', 
        sep=',',
        parse_dates=['BeginTime', 'EndTime']
    )

    # 1. Preparazione del DataFrame
    synthetic_meta['NbChild'] = pd.to_numeric(synthetic_meta['NbChild'], errors='coerce')

    df_res = synthetic_meta[['MetaVolume', 'MetaImpact', 'NbChild']].copy()
    df_res = df_res[df_res['NbChild'] > 1]

    df_res.drop(columns=['NbChild'], inplace=True)

    # 2. Creazione dei Bin Logaritmici
    min_vol = df_res['MetaVolume'].min()
    max_vol = df_res['MetaVolume'].max()

    bins = np.logspace(np.log10(min_vol), np.log10(max_vol), 101)

    # 3. Assegnazione dei metaordini ai Bin
    df_res['bin'] = pd.cut(df_res['MetaVolume'], bins=bins, include_lowest=True)

    # 4. Raggruppamento e Calcolo delle Medie
    grouped = df_res.groupby('bin', observed=True).agg({
        'MetaVolume': ['mean', 'std'],
        'MetaImpact': ['mean', 'std', 'count']
    }).dropna()

    grouped.columns = ['MetaVolume_mean', 'MetaVolume_std', 'MetaImpact_mean', 'MetaImpact_std', 'sample_count']

    # 5. Estrazione degli Array di Risultato
    x = grouped['MetaVolume_mean'].to_numpy()
    y = grouped['MetaImpact_mean'].to_numpy()

    x_err = grouped['MetaVolume_std'].to_numpy() / np.sqrt(grouped['sample_count'].to_numpy())
    y_err = grouped['MetaImpact_std'].to_numpy() / np.sqrt(grouped['sample_count'].to_numpy())

    color = cmap(i % 10)

    plt.plot(x, y, linestyle="", marker=marker, color=color, label=label)

x_theoretical = np.linspace(1e-6, 1e-3, 2)

plt.xscale("log")
plt.yscale("log")
plt.xlabel(r'$Q$')
plt.ylabel(r'$I(Q)$')
plt.legend(title="Configurations")
plt.grid(True, which="both", ls="-")
plt.ylim([1e-3, 5e-2])

plt.savefig(
    f'images\\impact_volume_configs\\{image_name}.png',
    dpi=300,
    bbox_inches='tight',
    pad_inches=0.05
)
plt.show()