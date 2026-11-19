import numpy as np
import os
from os import listdir
import gc

import methods_s

model = 'lmf_emp_tim_param_0.3'
#model = 'var_1000'
#model = 'lmf_emp_tim_0.3'
#model = ''

iterations = 1
n_filter = 2

# --- configurazione metaordini ---
mode = 'matching'         # 'hmm' (lunghezze geometriche) | 'hmm_lambda' (numero di metaordini attivi variabile)
                          # | 'mcmc' (linking MCMC, lunghezze Pareto)
                          # | 'mcmc_mixture' (MCMC a 2 classi lenta/veloce)
                          # | 'matching' (assegnazione a costo minimo, senza MCMC)
                          # mcmc_mixture e matching salvano 3 file: tutti, _slow, _fast
nb_traders = 3            # N (modelli a N fisso); puo' essere una lista, es. [2, 3, 4]: scelta per verosimiglianza
pareto_exp = 1.5          # esponente della Pareto per la lunghezza dei metaordini
lam = 0.3                 # (hmm_lambda) prob. di arrivo di un nuovo metaordine per passo; anche lista
max_pool = 30             # (hmm_lambda) max metaordini attivi nello stato nascosto
eps = 0.0                 # frazione di trade di rumore; anche lista, es. [0.0, 0.05, 0.1]
block_size = None         # parametri scelti per blocchi di block_size trade (None = per giorno)
drop_prob = 0.0           # probabilita' di scartare un metaordine con MetaImpact < 0 (0 = mai)
mcmc_K = 100              # (mcmc) finestra massima (in trade) tra due figli consecutivi dello stesso metaordine
mcmc_em = 30              # (mcmc) iterazioni di EM stocastico per apprendere lam(eta') e nu[n] (0 = nessun apprendimento)
mcmc_sweeps = 40          # (mcmc) sweep per iterazione EM
mcmc_stat = 10            # (mcmc) sweep usati per le statistiche per iterazione EM
mcmc_final = 200          # (mcmc) sweep finali di campionamento
mcmc_rho = 0.6            # (mcmc) parametro della proposta geometrica sul rango
mcmc_learn_files = 0      # (mcmc) >0: apprende i parametri una volta su questo numero di giorni (equispaziati nel
                          # periodo) e li congela; 0 = comportamento di mcmc_relearn (primo file / ogni file)
mcmc_burst_dt = 0.0       # (mcmc) secondi; >0 unisce le stampe consecutive con stesso segno e dt < soglia in un solo
                          # evento (consigliato 1e-4 sui dati reali). Il filtro n_filter allora conta gli EVENTI (NbEvents)
match_K = 100             # (matching) finestra massima (in trade) tra due figli consecutivi
match_m = 20              # (matching) n. massimo di predecessori candidati per trade (i piu' vicini dello stesso segno)
match_iter = 30           # (matching) iterazioni del punto fisso sulla ACF
match_gamma = 0.5         # (matching) passo del punto fisso
match_slow_len = 8        # (matching) metaordini con >= match_slow_len eventi -> 'slow', altrimenti 'fast'
match_learn_files = 0     # (matching) >0: apprende lam(lag) una volta su questo n. di giorni equispaziati
match_relearn = False     # (matching) True: riapprende lam(lag) su ogni file (default: appresa sul primo e riusata)
match_seed = 0
mcmc_alpha_f = 3.26       # (mcmc_mixture) esponente Pareto di riferimento della classe veloce (pareto_exp = classe lenta)
mcmc_relearn = False      # (mcmc) True: riapprende i parametri su ogni file (default: appresi sul primo e riusati)
pre_window = 1000         # n. di trade prima del primo figlio per la colonna PreImbalance

data_dir = 'database\\data'
if model != "":
    data_dir = data_dir + "_" + model

meta_dir = 'database\\meta'
if model != "":
    meta_dir = meta_dir + "_" + model

if not os.path.exists(meta_dir):
    os.makedirs(meta_dir)

paths = np.array(sorted(listdir(data_dir)))


def tag(x):
    """Valore o lista -> stringa per il nome del file (es. [2, 3] -> '2-3')."""
    xs = x if isinstance(x, (list, tuple, np.ndarray)) else [x]
    return '-'.join(f'{v:g}' if isinstance(v, (float, np.floating)) else str(v) for v in xs)


# --- nome del file: riflette tutti i parametri che cambiano il risultato ---
if mode == 'matching':
    filename = f'meta_s_match_K{match_K}_m{match_m}_s{match_slow_len}'
    if match_learn_files > 0:
        filename += f'_L{match_learn_files}'
    if mcmc_burst_dt > 0:
        filename += f'_B{mcmc_burst_dt:g}'
elif mode in ('mcmc', 'mcmc_mixture'):
    filename = (f'meta_s_mcmc_K{mcmc_K}_{pareto_exp}' if mode == 'mcmc'
                else f'meta_s_mcmcmix_K{mcmc_K}_{pareto_exp}_af{mcmc_alpha_f:g}')
    if mcmc_learn_files > 0:
        filename += f'_L{mcmc_learn_files}'
    if mcmc_burst_dt > 0:
        filename += f'_B{mcmc_burst_dt:g}'
elif mode == 'hmm':
    filename = f'meta_s_{tag(nb_traders)}_hmm_{pareto_exp}'
else:
    filename = f'meta_s_lam{tag(lam)}_hmmL_{pareto_exp}'
if mode not in ('mcmc', 'mcmc_mixture', 'matching') and np.any(np.asarray(eps) > 0):
    filename += f'_eps{tag(eps)}'
if mode not in ('mcmc', 'mcmc_mixture', 'matching') and block_size:
    filename += f'_blk{block_size}'

if drop_prob > 0:
    filename = filename + f'_drop{drop_prob}'

if n_filter > 2:
    filename = filename + f'_{n_filter}'

stem = filename
filename = stem + '.csv'

file_path = os.path.join(meta_dir, filename)
mix = mode in ('mcmc_mixture', 'matching')
out_paths = {'all': file_path}
if mix:
    out_paths['slow'] = os.path.join(meta_dir, stem + '_slow.csv')
    out_paths['fast'] = os.path.join(meta_dir, stem + '_fast.csv')

print(file_path, filename)

if os.path.exists(file_path):
    print(f"Skipping configuration ({mode}, N={nb_traders}, pareto={pareto_exp}) — {filename} already exists.")
    exit()

l = 0
first = True

if mode == 'matching' and match_learn_files > 0:
    sel = np.unique(np.linspace(0, len(paths) - 1, min(match_learn_files, len(paths))).round().astype(int))
    print('file usati per apprendere i parametri:', list(paths[sel]))
    methods_s.learn_matching_params(list(paths[sel]), data_dir, K=match_K, m=match_m, n_iter=match_iter,
                                    gamma=match_gamma, seed=match_seed)
    match_relearn = False

if mode in ('mcmc', 'mcmc_mixture') and mcmc_learn_files > 0:
    sel = np.unique(np.linspace(0, len(paths) - 1, min(mcmc_learn_files, len(paths))).round().astype(int))
    print('file usati per apprendere i parametri:', list(paths[sel]))
    if mix:
        methods_s.learn_mcmc_mix_params(list(paths[sel]), data_dir, pareto_exp, mcmc_alpha_f, K=mcmc_K,
                                        n_em=mcmc_em, n_sweeps=mcmc_sweeps, n_stat=mcmc_stat, rho=mcmc_rho)
    else:
        methods_s.learn_mcmc_params(list(paths[sel]), data_dir, pareto_exp, K=mcmc_K, n_em=mcmc_em,
                                    n_sweeps=mcmc_sweeps, n_stat=mcmc_stat, rho=mcmc_rho)
    mcmc_relearn = False

for path in paths:
    print(path)
    for it in range(iterations):
        meta, _ = methods_s.generate(path, nb_traders, pareto_exp, l, data_dir,
                                     mode=mode, drop_prob=drop_prob,
                                     pre_window=pre_window,
                                     eps=eps, lam=lam, block_size=block_size,
                                     max_pool=max_pool, mcmc_K=mcmc_K, mcmc_em=mcmc_em,
                                     mcmc_sweeps=mcmc_sweeps, mcmc_stat=mcmc_stat,
                                     mcmc_final=mcmc_final, mcmc_rho=mcmc_rho,
                                     mcmc_relearn=mcmc_relearn, mcmc_burst_dt=mcmc_burst_dt, mcmc_alpha_f=mcmc_alpha_f,
                                     match_K=match_K, match_m=match_m, match_iter=match_iter,
                                     match_gamma=match_gamma, match_slow_len=match_slow_len,
                                     match_relearn=match_relearn, match_seed=match_seed)
        meta = meta[(meta['NbEvents'] if 'NbEvents' in meta.columns else meta['NbChild']) >= n_filter]
        l += len(meta)

        meta.to_csv(file_path, mode='a', index=False, header=first)
        if mix:
            for cname in ('slow', 'fast'):
                meta[meta['Class'] == cname].to_csv(out_paths[cname], mode='a', index=False, header=first)
        first = False

        del meta
        gc.collect()