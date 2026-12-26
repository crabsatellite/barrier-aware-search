"""Follow-up to the frozen panel design. Independent draws, full Cholesky.
Run once with 2048 draws per state. No optional stopping. The first run stays in the record.
"""
from paired import Panel, V, U, P, Q, CMAES, summary, np, dump, ProcessPoolExecutor
from audit_core import ranks, val

def single(panel,es,seed):
    A=V.T@es.C@V;B=V.T@es.C@U;K=np.linalg.solve(A,B)
    R=P-Q
    L=np.linalg.cholesky(es.C)
    M=np.linalg.cholesky(P@es.C@P+Q@es.C@Q)
    rng=np.random.RandomState(176019+seed)
    scale=es.sigma
    bias=scale**2*np.sum(es.weights**2)*np.trace(K.T@A@K)
    out=[]
    for it in range(128):
        batch=16
        Z=rng.randn(batch*es.lam,85)
        def chosen(T):
            draws=scale*Z@T.T
            coord=(es.mean+draws)@P
            f=val(panel.tr,coord);d=(abs(val(panel.r0,coord))>=np.median(abs(f),axis=1)[:,None]).mean(axis=1)
            r=ranks(f)@panel.T;ix=np.argsort((-r+10*(d>.04)).reshape(batch,es.lam),axis=1)[:,:es.mu]
            return es.weights@draws.reshape(batch,es.lam,85)[np.arange(batch)[:,None],ix]
        df=chosen(L); dg=chosen(M); y=df@U; y0=dg@U; v=es.mean@U; d=df@V@K
        out.append(np.column_stack([y@v,d@v,np.sum(y*y-y0*y0-2*y0*v,axis=1),np.sum(d*d,axis=1)-bias]))
    a=np.vstack(out);delta=a[:,[0,2]]-a[:,[1,3]]
    return [a.mean(0).tolist(),delta.std(axis=0,ddof=1).tolist()]

def one(p):
    panel=Panel(p);r=[]
    for seed in range(60201+4*p,60205+4*p):
        es=CMAES(85,sigma0=.3,pop_size=20,sigma_max=100.,seed=seed)
        burn=[panel.step(es,'free','full')for _ in range(40)]
        r.append([seed,burn[-1],single(panel,es,seed)])
    return r
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6)as pool:
        rows=list(pool.map(one,range(8)))
    means=np.array([x[2][0] for row in rows for x in row])
    sd=np.array([x[2][1] for row in rows for x in row])
    est=means.mean(0)
    dif=est[[0,2]]-est[[1,3]]
    se=np.sqrt((sd**2).sum(0)/2048)/len(means)
    print('means',est,'diff',dif,'mcse',se,'z',dif/se)
    dump('followup.json',dict(rows=rows,means=est.tolist(),diff=dif.tolist(),mcse=se.tolist()))
