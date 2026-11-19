"""\
Versione del modello LMF a tre componenti con imitazione (herding).

Le popolazioni lenta e veloce sono quelle di lmf_mixture. Dopo ogni evento
(non necessariamente appartenente a un metaordine), con probabilita' p_herd
vengono generati ulteriori ordini dello stesso segno. Questi ordini sono
trattati come decisioni autonome: non consumano la lunghezza residua del
metaordine che ha eventualmente innescato la sequenza e hanno meta_id = -1.

Le sequenze imitativa hanno numero di follower H = 1 + G, con G geometrica
(parametro p_geom, supporto 0, 1, ...). Il trade iniziale non e' contato tra
questi follower.

Output: signs, meta_ids, origins, dove origins vale:
  0 = rumore; 1 = popolazione veloce; 2 = popolazione lenta; 3 = herding.
"""
import numpy as np
from numba import njit

DEFAULT_PARAMS = dict(
    q=0.65, n_fast=1, alpha_f=3.0, alpha_s=1.5,
    lam_s=0.3, p_rand=0.1, p_herd=0.3, p_geom=0.6,
)


@njit(cache=True)
def _sim(T, q, n_fast, alpha_f, alpha_s, lam_s,
        p_rand, p_herd, p_geom, seed):
    np.random.seed(seed)
    nid = 0

    # Popolazione veloce
    f_side = np.zeros(n_fast, np.int8)
    f_rem = np.zeros(n_fast, np.int64)
    f_id = np.zeros(n_fast, np.int64)
    for i in range(n_fast):
        f_side[i] = 1 if np.random.random() < 0.5 else -1
        f_rem[i] = int(np.random.pareto(alpha_f) + 1)
        f_id[i] = nid
        nid += 1

    # Pool della popolazione lenta
    cap = 400000
    s_side = np.zeros(cap, np.int8)
    s_rem = np.zeros(cap, np.int64)
    s_id = np.zeros(cap, np.int64)
    n = 0

    sign = np.zeros(T, np.int8)
    mid = np.full(T, -1, np.int64)
    origin = np.zeros(T, np.int8)

    k = 0
    while k < T:
        u = np.random.random()
        if u < p_rand:
            sg = 1 if np.random.random() < 0.5 else -1
            ident = -1
            typ = 0
        elif u < p_rand + q:
            i = np.random.randint(0, n_fast)
            sg = f_side[i]
            ident = f_id[i]
            typ = 1
            f_rem[i] -= 1
            if f_rem[i] <= 0:
                f_side[i] = 1 if np.random.random() < 0.5 else -1
                f_rem[i] = int(np.random.pareto(alpha_f) + 1)
                f_id[i] = nid
                nid += 1
        else:
            if n == 0 or np.random.random() < lam_s:
                if n < cap:
                    s_side[n] = 1 if np.random.random() < 0.5 else -1
                    s_rem[n] = int(np.random.pareto(alpha_s) + 1)
                    s_id[n] = nid
                    nid += 1
                    n += 1
            i = np.random.randint(0, n)
            sg = s_side[i]
            ident = s_id[i]
            typ = 2
            s_rem[i] -= 1
            if s_rem[i] <= 0:
                n -= 1
                s_side[i] = s_side[n]
                s_rem[i] = s_rem[n]
                s_id[i] = s_id[n]

        # Evento originario: consuma al massimo una unita' del metaordine.
        sign[k] = sg
        mid[k] = ident
        origin[k] = typ
        k += 1

        # Herding: follower autonomi, senza appartenenza al metaordine originario.
        if typ > 0 and k < T and np.random.random() < p_herd:
            n_followers = 1
            while np.random.random() > p_geom:
                n_followers += 1
            for _ in range(n_followers):
                if k >= T:
                    break
                sign[k] = sg
                mid[k] = -1
                origin[k] = 3
                k += 1

    return sign, mid, origin


def simulate_lmf_mixture(
    n_steps, q=0.65, n_fast=1, alpha_f=3.0, alpha_s=1.5,
    lam_s=0.3, p_rand=0.1, p_herd=0.3, p_geom=0.6, seed=None,
):
    """Simula il modello LMF con herding.

    Returns
    -------
    signs : ndarray float
        Segni delle transazioni (+1/-1).
    meta_ids : ndarray int64
        ID del metaordine per le transazioni LMF; -1 per rumore e follower
        imitativi, che non vengono assegnati a un metaordine.
    origins : ndarray int
        Origine: 0=rumore, 1=veloce, 2=lenta, 3=herding.
    """
    if int(n_steps) < 0:
        raise ValueError("n_steps deve essere non negativo")
    if int(n_fast) < 1:
        raise ValueError("n_fast deve essere almeno 1")
    if not (0.0 < lam_s < 1.0):
        raise ValueError("lam_s deve appartenere a (0, 1)")
    if q < 0 or p_rand < 0 or q + p_rand >= 1:
        raise ValueError("servono q>=0, p_rand>=0 e q+p_rand<1")
    if not (alpha_f > 0 and alpha_s > 0):
        raise ValueError("alpha_f e alpha_s devono essere positivi")
    if not (0.0 <= p_herd <= 1.0):
        raise ValueError("p_herd deve appartenere a [0, 1]")
    if not (0.0 < p_geom <= 1.0):
        raise ValueError("p_geom deve appartenere a (0, 1]")
    if seed is None:
        seed = int(np.random.randint(0, 2**31 - 1))

    s, m, o = _sim(
        int(n_steps), float(q), int(n_fast), float(alpha_f), float(alpha_s),
        float(lam_s), float(p_rand), float(p_herd), float(p_geom), int(seed),
    )
    return s.astype(float), m, o.astype(int)


if __name__ == "__main__":
    # Smoke test minimo
    s, m, o = simulate_lmf_mixture(10000, seed=123)
    assert len(s) == len(m) == len(o) == 10000
    assert np.all(np.isin(s, (-1.0, 1.0)))
    assert np.all(np.isin(o, (0, 1, 2, 3)))
    assert np.all(m[o == 3] == -1)
    print("OK", len(s), "trades; quota herding =", np.mean(o == 3))
