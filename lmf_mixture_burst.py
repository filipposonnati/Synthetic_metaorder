"""
lmf_mixture.py
==============
LMF a tre strati per riprodurre l'ACF dei segni dei dati reali (memoria breve + memoria lunga).

  1) POPOLAZIONE LENTA  : lambda-model (Lillo-Mike-Farmer) con lunghezze Pareto(alpha_s)  -> memoria lunga tau^-(alpha_s-1)
  2) POPOLAZIONE VELOCE : n_fast trader a pool fisso con lunghezze Pareto(alpha_f), alpha_f ~ 2-4
                          (metaordini corti che generano l'eccesso di correlazione a lag breve)
  3) RUMORE             : con probabilita' p_rand il trade ha segno casuale (id = -1)
  4) RAFFICHE           : ogni evento (non di rumore) viene ripetuto, con probabilita' p_burst, B = 2 + Geom(p_geom) volte
                          (stesso ordine eseguito contro piu' controparti). Le B stampe hanno lo stesso id.

Ad ogni passo-evento: con prob p_rand rumore; con prob q un trade dalla popolazione veloce; altrimenti dalla lenta.
Ritorna segni (+1/-1) e id del metaordine (progressivi, -1 per il rumore), nello stesso formato di
lmf_synthetic_market.generate_signs.

Uso:
    from lmf_mixture import simulate_lmf_mixture
    signs, meta_ids = simulate_lmf_mixture(n_steps, **params)
"""
import numpy as np
from numba import njit

DEFAULT_PARAMS = dict(q=0.76, n_fast=3, alpha_f=2.7, alpha_s=1.5, lam_s=0.31, p_rand=0.018, p_burst=0.23, p_geom=0.6)

@njit(cache=True)
def _sim(T, q, n_fast, alpha_f, alpha_s, lam_s, p_rand, p_burst, p_geom, seed):
    np.random.seed(seed)
    nid = 0
    f_side = np.zeros(n_fast, np.int8); f_rem = np.zeros(n_fast, np.int64); f_id = np.zeros(n_fast, np.int64)
    for i in range(n_fast):
        f_side[i] = 1 if np.random.random() < 0.5 else -1
        f_rem[i] = int(np.random.pareto(alpha_f) + 1); f_id[i] = nid; nid += 1
    cap = 400000
    s_side = np.zeros(cap, np.int8); s_rem = np.zeros(cap, np.int64); s_id = np.zeros(cap, np.int64); n = 0
    
    sign = np.zeros(T, np.int8)
    mid = np.zeros(T, np.int64)
    origin = np.zeros(T, np.int8)  # <--- Nuovo array per tracciare l'origine (0=rumore, 1=veloce, 2=lento)
    
    k = 0
    while k < T:
        u = np.random.random()
        if u < p_rand:
            sg = 1 if np.random.random() < 0.5 else -1; ident = -1; typ = 0
        elif u < p_rand + q:
            i = np.random.randint(0, n_fast)
            sg = f_side[i]; ident = f_id[i]; f_rem[i] -= 1; typ = 1
            if f_rem[i] <= 0:
                f_side[i] = 1 if np.random.random() < 0.5 else -1
                f_rem[i] = int(np.random.pareto(alpha_f) + 1); f_id[i] = nid; nid += 1
        else:
            if n == 0 or np.random.random() < lam_s:
                if n < cap:
                    s_side[n] = 1 if np.random.random() < 0.5 else -1
                    s_rem[n] = int(np.random.pareto(alpha_s) + 1); s_id[n] = nid; nid += 1; n += 1
            i = np.random.randint(0, n)
            sg = s_side[i]; ident = s_id[i]; s_rem[i] -= 1; typ = 2
            if s_rem[i] <= 0:
                n -= 1; s_side[i] = s_side[n]; s_rem[i] = s_rem[n]; s_id[i] = s_id[n]
        B = 1
        if typ > 0 and ident >= 0 and np.random.random() < p_burst:
            B = 2
            while np.random.random() > p_geom:
                B += 1
        for _ in range(B):
            if k < T:
                sign[k] = sg
                mid[k] = ident
                origin[k] = typ  # <--- Registra l'origine per il trade corrente (gestisce automaticamente anche i burst)
                k += 1
    return sign, mid, origin


def simulate_lmf_mixture(n_steps, q=0.65, n_fast=1, alpha_f=3.0, alpha_s=1.5, lam_s=0.3,
                         p_rand=0.1, p_burst=0.3, p_geom=0.6, seed=None):
    """Ritorna (signs float +-1, meta_ids int64, origins int8; 0=rumore, 1=veloce, 2=lento)."""
    if not (0 < lam_s < 1) or q < 0 or p_rand < 0 or q + p_rand >= 1:
        raise ValueError("parametri non validi: servono 0<lam_s<1, q>=0, p_rand>=0, q+p_rand<1")
    if seed is None:
        seed = int(np.random.randint(0, 2**31 - 1))
    
    s, m, o = _sim(int(n_steps), float(q), int(n_fast), float(alpha_f), float(alpha_s), float(lam_s),
                   float(p_rand), float(p_burst), float(p_geom), int(seed))
    return s.astype(float), m, o.astype(int)