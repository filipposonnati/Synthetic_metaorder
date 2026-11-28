"""Test di recupero per smc_mixture: segni da lmf_mixture_burst / lmf_mixture_herd -> filtro -> confronto con la verita'."""
import sys, time
sys.path.insert(0, 'ref')
import numpy as np, pandas as pd
import smc_mixture as sm
import lmf_mixture_burst as gb
import lmf_mixture_herd as gh

def surv(L, ks=(1, 2, 3, 5, 10, 30, 100)):
    return " ".join(f"P(L>={k})={np.mean(L >= k):.4f}" for k in ks)

def lengths(ids, valid):
    s = pd.Series(ids[valid]); return s.groupby(s).size().to_numpy()

def run(kind, T=60000, seed=1, fit=False):
    P = dict(q=0.65, n_fast=1, alpha_f=3.0, alpha_s=1.5, lam_s=0.3, p_rand=0.1, p_geom=0.6)
    if kind == 'burst':
        s, mid, org = gb.simulate_lmf_mixture(T, p_burst=0.3, seed=seed, **{k: v for k, v in P.items()})
    else:
        s, mid, org = gh.simulate_lmf_mixture(T, p_herd=0.3, seed=seed, **{k: v for k, v in P.items()})
    print(f"\n===== {kind}: T={T}; quote vere (rumore,veloce,lenta,copie) = {[round(float(np.mean(org==k)),3) for k in range(4)]}")
    # burst: nel generatore la copia e' origin=typ (1/2) -> ricostruisco il flag copia: stampa con stesso id della precedente
    if kind == 'burst':
        iscopy = np.r_[False, (mid[1:] == mid[:-1]) & (mid[1:] >= 0)]
        # (una nuova stampa dello stesso id non copia e' possibile per metaordini consecutivi: raro, ignorato)
        org_true = np.where(iscopy, 3, org)
    else:
        org_true = org
    p = sm.default_params(q=0.65, p_rand=0.1, lam_s=0.3, alpha_f=3.0, alpha_s=1.5, pc=0.3, p_geom=0.6)
    # verosimiglianza: vero vs perturbato
    for name, pp in [('vero', p), ('pc=0', dict(p, pc=0.0)), ('q=0.4', dict(p, q=0.4)), ('lam=0.2', dict(p, lam_s=0.2)),
                     ('alpha_f=2', dict(p, alpha_f=2.0)), ('p_rand=0.3', dict(p, p_rand=0.3))]:
        sm._seed(5)
        print(f"   ll/trade [{name:>10}] = {sm.pf_block(s, pp, 128, store=False)[0] / T:.4f}")
    t0 = time.time()
    for mode in ('burst', 'herd'):
        _, rid, nz, cls, org_inf = sm.assign_pf_mixture(s, np.zeros(T, int), p, copy_mode=mode, n_particles=256,
                                                         block_size=T, seed=3, verbose=False)
        if mode != kind:
            continue
        print(f"   tempo: {time.time()-t0:.1f}s")
        print("   quote inferite (rumore,veloce,lenta,copie) =", [round(float(np.mean(org_inf == k)), 3) for k in range(4)])
        cm = pd.crosstab(pd.Series(org_true, name='vera'), pd.Series(org_inf, name='inferita'), normalize='index').round(2)
        print("   matrice di confusione dell'origine (righe = vera):\n", cm.to_string())
        # lunghezze (in stampe) dei metaordini
        valid_t = mid >= 0
        valid_r = ~nz
        Lt, Lr = lengths(mid, valid_t), lengths(rid, valid_r)
        print("   vero    :", surv(Lt), f"n={len(Lt)}")
        print("   filtro  :", surv(Lr), f"n={len(Lr)}")
        # solo metaordini lenti
        slow_true = valid_t & (org == 2)
        slow_rec = valid_r & (cls == 0)
        print("   vero lenti  :", surv(lengths(mid, slow_true)))
        print("   filtro lenti:", surv(lengths(rid, slow_rec)))
        # purezza
        df = pd.DataFrame({'rec': rid, 'true': mid})
        d = df[(~nz) & (mid >= 0)]
        g = d.groupby('rec')['true'].agg(['nunique', 'size']); g = g[g['size'] >= 2]
        print(f"   purezza: {100*(g['nunique']==1).mean():.1f}% dei metaordini ricostruiti (L>=2) hanno un solo id vero")
        top = d.groupby('true')['rec'].agg(lambda x: x.value_counts().iloc[0] / len(x)); sz = d.groupby('true').size()
        for lo in (2, 10, 50):
            print(f"   frazione dei trade dei veri metaordini (L>={lo}) nel blocco dominante: {top[sz>=lo].mean():.3f}")
    if fit:
        t0 = time.time()
        init = dict(q=0.5, p_rand=0.2, lam_s=0.2, alpha_f=2.0, alpha_s=1.5, pc=0.2, p_geom=0.5)
        pf, llp = sm.fit_params(s, init=init, free=('q', 'p_rand', 'lam_s', 'alpha_f', 'pc', 'p_geom'), fit_len=30000, n_particles=96, maxiter=300)
        print(f"   fit in {time.time()-t0:.0f}s (veri: q=.65 p_rand=.1 lam=.3 alpha_f=3 pc=.3 p_geom=.6)")

if __name__ == '__main__':
    kind = sys.argv[1] if len(sys.argv) > 1 else 'burst'
    run(kind, fit=(len(sys.argv) > 2 and sys.argv[2] == 'fit'))