"""Test di recupero: segni dal lambda-model (Pareto vera) -> filtro a particelle -> confronto con gli id veri."""
import sys
import time
import numpy as np
import pandas as pd
from numba import njit

import smc_lambda


@njit(cache=True)
def sim_lambda(T, alpha, lam, p_noise, seed):
    np.random.seed(seed)
    cap = 100000
    sg = np.zeros(cap, np.int8); rem = np.zeros(cap, np.int64); mid = np.zeros(cap, np.int64)
    n = 0
    nid = 0
    flow = np.zeros(T, np.int8)
    ids = np.full(T, -1, np.int64)
    for t in range(T):
        if n == 0 or np.random.random() < lam:
            sg[n] = 1 if np.random.random() < 0.5 else -1
            rem[n] = int(np.random.pareto(alpha) + 1)
            mid[n] = nid; nid += 1; n += 1
        if p_noise > 0 and np.random.random() < p_noise:
            flow[t] = 1 if np.random.random() < 0.5 else -1
        else:
            i = np.random.randint(0, n)
            flow[t] = sg[i]; ids[t] = mid[i]; rem[i] -= 1
            if rem[i] <= 0:
                n -= 1; sg[i] = sg[n]; rem[i] = rem[n]; mid[i] = mid[n]
    return flow, ids


def lengths(ids):
    s = pd.Series(ids[ids >= 0])
    return s.groupby(s).size().to_numpy()


def report(name, L):
    ks = (1, 2, 3, 5, 10, 30, 100)
    sf = [np.mean(L >= k) for k in ks]
    print(f"{name:>9}: n={len(L):6d} mean={L.mean():6.2f} | " + " ".join(f"P(L>={k})={v:.4f}" for k, v in zip(ks, sf)))


if __name__ == '__main__':
    alpha, lam, noise = 1.5, 0.3, float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    T = 60000
    flow, ids = sim_lambda(T, alpha, lam, noise, 1)
    print(f"alpha={alpha} lam={lam} p_noise={noise} T={T}")

    t0 = time.time()
    _, mid, nz = smc_lambda.assign_pf(flow, np.zeros(T, int), alpha, [0.2, 0.3, 0.38], [0.0, noise] if noise else [0.0],
                                      n_particles=256, n_grid_particles=64, block_size=T, max_pool=64, seed=3)
    print(f"tempo: {time.time() - t0:.1f}s")
    mid = np.where(nz, -1, mid)
    report("vero", lengths(ids))
    report("filtro", lengths(mid))

    # purezza: quota dei metaordini ricostruiti (L>=2) con un solo id vero; e completezza dei veri
    df = pd.DataFrame({'rec': mid, 'true': ids})
    d = df[(df.rec >= 0) & (df.true >= 0)]
    g = d.groupby('rec')['true'].agg(['nunique', 'size'])
    g = g[g['size'] >= 2]
    print(f"purezza: {100 * (g['nunique'] == 1).mean():.1f}% dei metaordini ricostruiti (L>=2) contengono un solo metaordine vero")
    top = d.groupby('true')['rec'].agg(lambda x: x.value_counts().iloc[0] / len(x))
    sz = d.groupby('true').size()
    for lo in (2, 10, 50):
        m = sz >= lo
        print(f"frazione dei trade di un metaordine vero (L>={lo}) nel suo blocco ricostruito dominante: {top[m].mean():.3f}")