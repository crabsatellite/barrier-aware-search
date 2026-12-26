"""Follow-up distinguishing terminal energy and displacement from the fork."""
from paired import np, ProcessPoolExecutor, Panel, CMAES, summary, U, dump, copy
from audit_core import json, pinned, hashlib

def one(panel):
    p=Panel(panel)
    out=[]
    for seed in range(60201+4*panel,60205+4*panel):
        base=CMAES(85,sigma0=.3,pop_size=20,sigma_max=100.,seed=seed)
        warm=[p.step(base,'free','full') for _ in range(40)]
        view=[base.mean,base.C,base.p_sigma,base.p_c,np.array([base.sigma,base.gen])]
        fingerprint=hashlib.sha256(b''.join(np.asarray(z,dtype='<f8').tobytes()for z in view)).hexdigest()
        v=base.mean@U
        row=dict(seed=seed,start=float(v@v),checkpoint=fingerprint,arms={})
        for mode in ['score','full']:
            for arm in ['free','cut']:
                alt=copy.deepcopy(base);alt.best_ever=None
                trace=[p.step(alt,arm,mode)for _ in range(40)]
                delta=(alt.mean-base.mean)@U;end=alt.mean@U
                row['arms'][mode+'_'+arm]=[float(delta@delta),float(2*v@delta),float(end@end)]
        out.append(row)
    return out
def main():
    # The four checkpoints are best-so-far records. Distinguish a
    # coefficient cutoff, a terminal indicator and an observed transition.
    raw=json.loads(pinned('data/jmlr_revision/crossopt_30seed.json','b45f1bb4c37f7a67db1586c8021d27a781f2150f32f37b49a021abcef91b6ca4'))
    counts={}
    for suffix in ['full','sep','isotropic']:
        runs=[r for r in raw.values() if isinstance(r,dict) and r.get('variant')==suffix]
        assert len(runs)==30
        rows=[]
        for r in runs:
            f=r['final']; t=r['trajectory']
            assert [a['gen']for a in t]==[500,1000,2000,3000]
            h=f['phi_sens']>.05; g=not f['feasible']
            rows.append([h,g,g and h,any(a['feasible']and not b['feasible']for a,b in zip(t,t[1:]))])
        counts[suffix]=np.array(rows).sum(0).tolist()
    with ProcessPoolExecutor(max_workers=5) as pool: panels=list(pool.map(one,range(8)))
    report=dict()
    for mode in ['score','full']:
        a=np.array([[[r['arms'][mode+'_'+arm]for arm in ['free','cut']] for r in panel]for panel in panels])
        gaps=(a[:,:,0]-a[:,:,1]).mean(1)
        assert np.allclose(gaps[:,0]+gaps[:,1],gaps[:,2])
        report[mode]=dict(mean=a.mean((0,1)).tolist(),gap_and_se=[summary(g) for g in gaps.T],positive=(gaps>0).sum(0).tolist())
    print(counts);print(report)
    dump('displacement.json',dict(panels=panels,report=report,archived_counts=counts))
if __name__=='__main__':main()
