"""
lmf_mixture_burst_lambda.py
===========================
Variante di lmf_mixture_burst.py in cui ENTRAMBE le popolazioni di metaordini sono generate
da un lambda-model (Lillo-Mike-Farmer) a pool variabile:

  1) POPOLAZIONE LENTA  : lambda-model con lunghezze Pareto(alpha_s) e probabilita' di arrivo lam_s
  2) POPOLAZIONE VELOCE : lambda-model con lunghezze Pareto(alpha_f) e probabilita' di arrivo lam_f
                          (al posto dei n_fast trader a pool fisso della versione originale)
  3) RUMORE             : con probabilita' p_rand il trade ha segno casuale (id = -1)
  4) RAFFICHE           : ogni evento (non di rumore) viene ripetuto, con probabilita' p_burst,
                          B = 2 + Geom(p_geom) volte. Le B stampe hanno lo stesso id.

Ad ogni passo-evento: con prob p_rand rumore; con prob q un passo del lambda-model veloce;
altrimenti un passo del lambda-model lento. Ogni "passo" di un lambda-model consiste in:
  - arrivo: se il pool e' vuoto, o con probabilita' lam, entra un nuovo metaordine (segno +-1, lunghezza Pareto);
  - esecuzione: un metaordine del pool scelto a caso esegue un trade; se la lunghezza residua
    arriva a 0 esce dal pool.

Stabilita': il pool di un lambda-model e' stazionario se lam < 1/E[L] = 1/zeta(alpha)
(per alpha=1.5 circa 0.383). Valori piu' alti vengono ridotti a 0.98 * 1/zeta(alpha).

Ritorna (segni +-1, id metaordine progressivi [-1 = rumore], origine: 0=rumore, 1=veloce, 2=lento),
nello stesso formato di lmf_mixture_burst.simulate_lmf_mixture.

Uso:
    from lmf_mixture_burst_lambda import simulate_lmf_mixture
    signs, meta_ids, origins = simulate_lmf_mixture(n_steps, **params)
"""
import numpy as np
from numba import njit
from scipy.special import zeta

DEFAULT_PARAMS = dict(q=0.76, alpha_f=2.7, lam_f=0.5, alpha_s=1.5, lam_s=0.31,
                      p_rand=0.018, p_burst=0.23, p_geom=0.6)


@njit(cache=True)
def _sim(T, q, alpha_f, lam_f, alpha_s, lam_s, p_rand, p_burst, p_geom, seed):
    np.random.seed(seed)
    cap = 400000
    # due pool (indice 0 = lento, 1 = veloce)
    side = np.zeros((2, cap), np.int8)
    rem = np.zeros((2, cap), np.int64)
    pid = np.zeros((2, cap), np.int64)
    n = np.zeros(2, np.int64)
    alphas = np.array([alpha_s, alpha_f])
    lams = np.array([lam_s, lam_f])
    nid = 0

    sign = np.zeros(T, np.int8)
    mid = np.zeros(T, np.int64)
    origin = np.zeros(T, np.int8)

    k = 0
    while k < T:
        u = np.random.random()
        sg = 1
        ident = -1
        typ = 0
        if u < p_rand:
            sg = 1 if np.random.random() < 0.5 else -1
        else:
            p = 1 if u < p_rand + q else 0      # pool: 1 = veloce, 0 = lento
            typ = 1 if p == 1 else 2
            # --- arrivo ---
            if n[p] == 0 or np.random.random() < lams[p]:
                if n[p] < cap:
                    j = n[p]
                    side[p, j] = 1 if np.random.random() < 0.5 else -1
                    rem[p, j] = int(np.random.pareto(alphas[p]) + 1)
                    pid[p, j] = nid
                    nid += 1
                    n[p] += 1
            # --- esecuzione ---
            i = np.random.randint(0, n[p])
            sg = side[p, i]
            ident = pid[p, i]
            rem[p, i] -= 1
            if rem[p, i] <= 0:
                n[p] -= 1
                last = n[p]
                side[p, i] = side[p, last]
                rem[p, i] = rem[p, last]
                pid[p, i] = pid[p, last]
        # --- raffiche ---
        B = 1
        if typ > 0 and ident >= 0 and np.random.random() < p_burst:
            B = 2
            while np.random.random() > p_geom:
                B += 1
        for _ in range(B):
            if k < T:
                sign[k] = sg
                mid[k] = ident
                origin[k] = typ
                k += 1
    return sign, mid, origin


def _lam_max(alpha):
    """Valore critico 1/E[L] = 1/zeta(alpha) del lambda-model con lunghezze Pareto(alpha)."""
    return 1.0 / float(zeta(alpha))


def simulate_lmf_mixture(n_steps, q=0.65, alpha_f=3.0, lam_f=0.5, alpha_s=1.5, lam_s=0.3,
                         p_rand=0.1, p_burst=0.3, p_geom=0.6, seed=None):
    """Ritorna (signs float +-1, meta_ids int64, origins int; 0=rumore, 1=veloce, 2=lento)."""
    if not (0 < lam_s < 1) or not (0 < lam_f < 1) or q < 0 or p_rand < 0 or q + p_rand >= 1:
        raise ValueError("parametri non validi: servono 0<lam_s<1, 0<lam_f<1, q>=0, p_rand>=0, q+p_rand<1")
    if alpha_s <= 1 or alpha_f <= 1:
        raise ValueError("alpha_s e alpha_f devono essere > 1 (media di Pareto finita)")
    lam_s = min(lam_s, 0.98 * _lam_max(alpha_s))
    lam_f = min(lam_f, 0.98 * _lam_max(alpha_f))
    if seed is None:
        seed = int(np.random.randint(0, 2**31 - 1))

    s, m, o = _sim(int(n_steps), float(q), float(alpha_f), float(lam_f), float(alpha_s), float(lam_s),
                   float(p_rand), float(p_burst), float(p_geom), int(seed))
    return s.astype(float), m, o.astype(int)


if __name__ == '__main__':
    s, m, o = simulate_lmf_mixture(1_000_000, **DEFAULT_PARAMS, seed=0)
    print("trade:", len(s), "| metaordini:", len(np.unique(m[m >= 0])))
    print("quota rumore/veloce/lento:", [round(float(np.mean(o == k)), 3) for k in (0, 1, 2)])