"""Reconstruct the branch point independently. Compare the update-state fingerprint."""
from paired import np, Panel, U, share, CMAES, ProcessPoolExecutor, dump
from audit_core import Path, json, hashlib
def run(panel):
    d=Panel(panel); row=[]
    for seed in range(60201+panel*4,60205+panel*4):
        es=CMAES(85,pop_size=20,sigma0=.3,sigma_max=100.,seed=seed)
        for _ in range(40):d.step(es,'free','full')
        sha=hashlib.sha256()
        for a in [es.mean,es.C,es.p_sigma,es.p_c,[es.sigma,es.gen]]:sha.update(np.array(a,dtype='<f8').tobytes())
        w=es.mean[None,:];f,r,density=d.scores(w)
        r2=1-((f-f@d.H.T)**2).sum()/max(1e-15,((f-f.mean())**2).sum())
        proxy=share(w)[0,[0,1,5,6,7]].sum()
        row.append(dict(seed=seed,checkpoint=sha.hexdigest(),density=float(density[0]),r2=float(r2),proxy=float(proxy),
                        feasible=bool(density[0]<=.04 and r2<.99 and proxy<.8)))
    return row
if __name__=='__main__':
    expected=json.loads(Path('displacement.json').read_bytes())['panels']
    with ProcessPoolExecutor(max_workers=4)as pool: draws=list(pool.map(run,range(8)))
    rows=[r for p in draws for r in p]
    assert [(r['seed'],r['checkpoint'])for r in rows]==[(a['seed'],a['checkpoint'])for p in expected for a in p]
    print(len(rows),'matched states',sum(r['feasible'] for r in rows),'feasible',min(r['density']for r in rows))
    dump('fork-means.json',rows)
