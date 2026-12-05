import numpy as np
import os
from os import listdir
import gc

import methods_s

#model = 'lmf_mix_emp_tim_param_0.3_b'
#model = 'var_1000'
#model = 'lmf_emp_tim_0.3'
model = ''

iterations = 1
n_filter = 2

# --- configurazione metaordini ---
mode = 'pf_mixture'       # 'hmm' (lunghezze geometriche) | 'hmm_pareto' (lunghezze Pareto)
                          # | 'hmm_lambda' (numero di metaordini attivi variabile)
                          # | 'pf_lambda' (filtro a particelle, lambda-model con lunghezze Pareto VERE)
                          # | 'pf_mixture' (filtro a particelle che inverte lmf_mixture_burst/herd; salva 3 file: tutti, _slow, _fast)
                          # | 'pf_mixture_lambda' (come pf_mixture ma con popolazione lenta E veloce lambda-model,
                          #                        cioe' inverte lmf_mixture_burst_lambda; salva 3 file: tutti, _slow, _fast)
                          # | 'mcmc' (linking MCMC, lunghezze Pareto)
                          # | 'mcmc_mixture' (MCMC a 2 classi lenta/veloce; salva 3 file: tutti, _slow, _fast) | 'truth'
nb_traders = 4            # N (modelli a N fisso); puo' essere una lista, es. [2, 3, 4]: scelta per verosimiglianza
pareto_exp = 1.4          # esponente della Pareto per la lunghezza dei metaordini
n_types = 6               # (hmm_pareto) n. di componenti della miscela di geometriche (5-6 consigliato)
lam = 0.3                 # (hmm_lambda, pf_lambda) prob. di arrivo di un nuovo metaordine per passo; anche lista
                          # (pf_lambda: il valore critico e' 1/zeta(pareto_exp), ~0.383 per 1.5)
max_pool = 50             # (hmm_lambda) max metaordini attivi nello stato nascosto
eps = 0.0                 # frazione di trade di rumore; anche lista, es. [0.0, 0.05, 0.1]
block_size = None         # parametri scelti per blocchi di block_size trade (None = per giorno)
drop_prob = 0.0           # probabilita' di scartare un metaordine con MetaImpact < 0 (0 = mai)
pf_particles = 256        # (pf_lambda) n. di particelle del run finale
pf_grid_particles = 64    # (pf_lambda) n. di particelle per i run della griglia (lam, eps)
pf_block = 60000          # (pf_lambda) trade per blocco (memoria ~ pf_block * pf_particles * 6 byte); i metaordini non attraversano i blocchi
pf_max_pool = 64          # (pf_lambda) max metaordini attivi per particella (alzare se "pool pieno" > 1%)
mcmc_K = 1000             # (mcmc) finestra massima (in trade) tra due figli consecutivi dello stesso metaordine
mcmc_em = 100              # (mcmc) iterazioni di EM stocastico per apprendere lam(eta') e nu[n] (0 = nessun apprendimento)
mcmc_sweeps = 100          # (mcmc) sweep per iterazione EM
mcmc_stat = 50            # (mcmc) sweep usati per le statistiche per iterazione EM
mcmc_final = 250          # (mcmc) sweep finali di campionamento
mcmc_rho = 0.6            # (mcmc) parametro della proposta geometrica sul rango
mcmc_learn_files = 10

     # (mcmc) >0: apprende i parametri una volta su questo numero di giorni (equispaziati nel
                          # periodo) e li congela; 0 = comportamento di mcmc_relearn (primo file / ogni file)
mcmc_burst_dt = 0.0       # (mcmc) secondi; >0 unisce le stampe consecutive con stesso segno e dt < soglia in un solo
                          # evento (consigliato 1e-4 sui dati reali). Il filtro n_filter allora conta gli EVENTI (NbEvents)
mcmc_alpha_f = 3.26       # (mcmc_mixture) esponente Pareto di riferimento della classe veloce (pareto_exp = classe lenta)
mcmc_relearn = False      # (mcmc) True: riapprende i parametri su ogni file (default: appresi sul primo e riusati)
# --- (pf_mixture) parametri del modello burst/herd: mettere QUI i valori usati nel generatore che riproduce l'ACF ---
pfm_copy = 'burst'        # 'burst': le copie appartengono al metaordine | 'herd': le copie sono ordini autonomi (Noise)
#pfm_params = dict(q=0.7271357959817075, p_rand=0.09694934878819295, lam_s=0.20093702627834187, alpha_f=3.017942351947882, pc=0.4062723539276749, p_geom=0.6, n_fast=1)   # pc = p_burst / p_herd; alpha_s = pareto_exp
#pfm_params = dict(q=0.735, p_rand=0.0835, lam_s=0.198, alpha_f=3.39, pc=0.4192, p_geom=0.6, n_fast=3)
pfm_params = dict(q=0.7434, n_fast=2, alpha_f=2.866, alpha_s=1.5, lam_s=0.3047, p_rand=0.0174, p_burst=0.2323, p_geom=0.6)
pfm_fit = False           # True: stima per massima verosimiglianza i parametri in pfm_fit_free partendo da pfm_params
pfm_fit_free = ('q', 'p_rand', 'lam_s', 'alpha_f', 'pc', 'p_geom')
pfm_fit_files = 100        # n. di giorni (equispaziati) usati per la stima
pfm_particles = 256       # n. di particelle del run finale
pfm_block = 60000         # trade per blocco (memoria ~ pfm_block * pfm_particles * 7 byte); i metaordini non attraversano i blocchi
pfm_max_pool = 512         # max metaordini lenti attivi per particella (alzare se "pool pieno" > 1%)
# --- (pf_mixture_lambda) modello burst/herd con popolazione lenta E veloce lambda-model ---
pfml_copy = 'burst'       # 'burst': le copie appartengono al metaordine | 'herd': le copie sono ordini autonomi (Noise)
pfml_params = dict(q=0.665, p_rand=0.106, lam_s=0.273, lam_f=0.196, alpha_f=2.90, pc=0.241, p_geom=0.6)
                          # mettere QUI i valori fittati da lmf_mixture_fit_binned_lambda (pc = p_burst); alpha_s = pareto_exp
pfml_fit = False          # True: stima per massima verosimiglianza i parametri in pfml_fit_free partendo da pfml_params
pfml_fit_free = ('q', 'p_rand', 'lam_s', 'lam_f', 'alpha_f', 'pc', 'p_geom')
pfml_fit_files = 100      # n. di giorni (equispaziati) usati per la stima
pfml_particles = 256      # n. di particelle del run finale
pfml_block = 60000        # trade per blocco (memoria ~ pfml_block * pfml_particles * 7 byte); i metaordini non attraversano i blocchi
pfml_max_pool = 512       # max metaordini lenti attivi per particella (alzare se "pool pieno lento" > 1%)
pfml_max_pool_fast = 64   # max metaordini veloci attivi per particella (alzare se "pool pieno veloce" > 1%)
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
if mode == 'truth':
    filename = 'meta_s_truth'
else:
    if mode in ('mcmc', 'mcmc_mixture'):
        filename = (f'meta_s_mcmc_K{mcmc_K}_{pareto_exp}' if mode == 'mcmc'
                    else f'meta_s_mcmcmix_K{mcmc_K}_{pareto_exp}_af{mcmc_alpha_f:g}')
        if mcmc_learn_files > 0:
            filename += f'_L{mcmc_learn_files}'
        if mcmc_burst_dt > 0:
            filename += f'_B{mcmc_burst_dt:g}'
    elif mode == 'hmm':
        filename = f'meta_s_{tag(nb_traders)}_hmm_{pareto_exp}'
    elif mode == 'hmm_pareto':
        filename = f'meta_s_{tag(nb_traders)}_hmmP{n_types}_{pareto_exp}'
    elif mode == 'pf_lambda':
        filename = f'meta_s_lam{tag(lam)}_pf{pf_particles}_{pareto_exp}'
    elif mode == 'pf_mixture':
        filename = (f'meta_s_pfmix_{pfm_copy}_q{pfm_params.get("q", 0.65):g}_pc{pfm_params.get("pc", 0.3):g}'
                f'_af{pfm_params.get("alpha_f", 3.0):g}_{pareto_exp}' + ('_fit' if pfm_fit else ''))
    elif mode == 'pf_mixture_lambda':
        filename = (f'meta_s_pfmixlam_{pfml_copy}_q{pfml_params.get("q", 0.65):g}_pc{pfml_params.get("pc", 0.3):g}'
                f'_lf{pfml_params.get("lam_f", 0.5):g}_af{pfml_params.get("alpha_f", 3.0):g}_{pareto_exp}'
                + ('_fit' if pfml_fit else ''))
    else:
        filename = f'meta_s_lam{tag(lam)}_hmmL_{pareto_exp}'
    if mode not in ('mcmc', 'mcmc_mixture', 'pf_mixture', 'pf_mixture_lambda') and np.any(np.asarray(eps) > 0):
        filename += f'_eps{tag(eps)}'
    if mode not in ('mcmc', 'mcmc_mixture', 'pf_lambda', 'pf_mixture', 'pf_mixture_lambda') and block_size:
        filename += f'_blk{block_size}'
    if mode == 'pf_lambda':
        filename += f'_pfblk{pf_block}'

if drop_prob > 0:
    filename = filename + f'_drop{drop_prob}'

if n_filter > 2:
    filename = filename + f'_{n_filter}'

stem = filename
filename = stem + '.csv'

file_path = os.path.join(meta_dir, filename)
mix = mode in ('mcmc_mixture', 'pf_mixture', 'pf_mixture_lambda')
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

if mode == 'pf_mixture':
    pfm_params = dict(pfm_params, alpha_s=float(pareto_exp))
    if pfm_fit:
        sel = np.unique(np.linspace(0, len(paths) - 1, min(pfm_fit_files, len(paths))).round().astype(int))
        print('file usati per stimare i parametri:', list(paths[sel]))
        pfm_params = methods_s.learn_pfm_params(list(paths[sel]), data_dir, init=pfm_params, free=pfm_fit_free)
    print('[pf_mixture] parametri:', pfm_params)

if mode == 'pf_mixture_lambda':
    pfml_params = dict(pfml_params, alpha_s=float(pareto_exp))
    if pfml_fit:
        sel = np.unique(np.linspace(0, len(paths) - 1, min(pfml_fit_files, len(paths))).round().astype(int))
        print('file usati per stimare i parametri:', list(paths[sel]))
        pfml_params = methods_s.learn_pfml_params(list(paths[sel]), data_dir, init=pfml_params,
                                                  free=pfml_fit_free)
    print('[pf_mixture_lambda] parametri:', pfml_params)

for path in paths:
    print(path)
    for it in range(iterations):
        meta, _ = methods_s.generate(path, nb_traders, pareto_exp, l, data_dir,
                                     mode=mode, drop_prob=drop_prob,
                                     pre_window=pre_window, n_types=n_types,
                                     eps=eps, lam=lam, block_size=block_size,
                                     max_pool=max_pool, mcmc_K=mcmc_K, mcmc_em=mcmc_em,
                                     mcmc_sweeps=mcmc_sweeps, mcmc_stat=mcmc_stat,
                                     mcmc_final=mcmc_final, mcmc_rho=mcmc_rho,
                                     mcmc_relearn=mcmc_relearn, mcmc_burst_dt=mcmc_burst_dt, mcmc_alpha_f=mcmc_alpha_f,
                                     pf_particles=pf_particles, pf_grid_particles=pf_grid_particles,
                                     pf_block=pf_block, pf_max_pool=pf_max_pool,
                                     pfm_params=pfm_params, pfm_copy=pfm_copy, pfm_particles=pfm_particles,
                                     pfm_block=pfm_block, pfm_max_pool=pfm_max_pool,
                                     pfml_params=pfml_params, pfml_copy=pfml_copy,
                                     pfml_particles=pfml_particles, pfml_block=pfml_block,
                                     pfml_max_pool=pfml_max_pool, pfml_max_pool_fast=pfml_max_pool_fast)
        meta = meta[(meta['NbEvents'] if 'NbEvents' in meta.columns else meta['NbChild']) >= n_filter]
        l += len(meta)

        meta.to_csv(file_path, mode='a', index=False, header=first)
        if mix:
            for cname in ('slow', 'fast'):
                meta[meta['Class'] == cname].to_csv(out_paths[cname], mode='a', index=False, header=first)
        first = False

        del meta
        gc.collect()