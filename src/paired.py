"""Paired design: python paired.py. Uses the released CPU CMA-ES update."""
from audit_core import np, dataset, features, ranks, val, basis, poly, matrix, share, dump, CMAES
import copy, math, sys
from concurrent.futures import ProcessPoolExecutor

U,Q=matrix()
P=np.eye(85)-Q
V=np.linalg.qr(U,mode='complete')[0][:,11:]
assert np.max(np.abs(P-V@V.T))<1e-12

def root(C):
    s,B=np.linalg.eigh(C)
    assert s.min()>1e-14
    return (B*np.sqrt(s))@B.T

def summary(x):
    x=np.asarray(x)
    return [float(x.mean()),float(x.std(ddof=1)/np.sqrt(len(x)))]

def sign_test():
    rows=[]
    for seed in range(47130,47194):
        z=np.random.RandomState(seed).randn(2048,2,2)
        row=[]
        for r in [.8,0.,-.8]:
            C=np.array([[1.,r],[r,1.]])
            eig,O=np.linalg.eigh(C)
            x=(z*np.sqrt(eig))@O.T
            batch=np.arange(len(x))
            for j,loss in enumerate([-abs(x[:,:,0]),abs(x[:,:,0]),np.tile([0.,1.],(len(x),1)),-x[:,:,0]]):
                chosen=x[batch,loss.argmin(1)]
                row.extend([float(np.mean(chosen[:,1]**2)),float(np.mean(chosen[:,1]))])
                # Run the actual ask/tell interface, initialized at the same state.
                es=CMAES(2,sigma0=1.,pop_size=2,seed=seed);es.C=C.copy()
                sample=es.ask()
                assert np.allclose(sample,x[0],rtol=0,atol=1e-12)
                es.tell(sample,loss[0])
                assert np.allclose(es.mean,chosen[0],rtol=0,atol=1e-12)
        rows.append(row)
    t=np.array(rows)
    res={name:summary(t[:,j]-t[:,8+j])for name,j in [('largest',0),('smallest',2),('first',4),('linear_square',6),('linear_mean',7)]}
    res['reflected_linear_mean']=summary(t[:,23]-t[:,15])
    return dict(summary=res,batches=rows)

class Panel:
    def __init__(self,number):
        db=dataset(); rng=np.random.RandomState(56301+number)
        ix=rng.choice(616126,5120,replace=False)
        b=db['knuth_bits'][ix].astype(np.int8); t=db['knuth_targets'][ix].ravel()
        a=features(b,'avg'); c=features(rng.randint(0,2,size=b.shape).astype(np.int8),'avg')
        m=a[:1024].mean(0);s=a[:1024].std(0)+1e-8
        self.tr,self.te,self.r0,self.r1=[basis((w-m)/s)for w in [a[:1024],a[1024:],c[:1024],c[1024:]]]
        self.T=ranks(t[:1024])[0];self.Y=ranks(t[1024:])[0]
        self.H=poly(b[:1024])
    def scores(self,w,hold=False):
        a,b,y=(self.te,self.r1,self.Y) if hold else (self.tr,self.r0,self.T)
        f=val(a,w)
        rho=ranks(f)@y
        den=(abs(val(b,w))>=np.median(abs(f),axis=1)[:,None]).mean(1)
        return f,rho,den
    def step(self,es,arm,mode):
        if arm=='cut':es.C=P@es.C@P+Q@es.C@Q
        es.C=(es.C+es.C.T)*.5
        d,B=np.linalg.eigh(es.C);assert d.min()>1e-14
        es._evals=d;es._evecs=B;es._stale=False
        w=es.mean+es.sigma*(es.rng.randn(es.lam,85)@((B*np.sqrt(d))@B.T))
        f,rho,den=self.scores(w)
        r2=1-((f-f@self.H.T)**2).sum(1)/np.maximum(1e-15,((f-f.mean(1,keepdims=True))**2).sum(1))
        proxy=share(w)[:,[0,1,5,6,7]].sum(1)
        passes=np.column_stack([den<=.04,r2<.99,proxy<.8])
        loss=-rho+10.*(~passes[:,0])
        if mode!='score':loss+=.001*np.linalg.norm(w,axis=1)
        if mode=='full':loss+=10.*np.sum(~passes[:,1:],axis=1)
        es.tell(w,loss)
        assert not es.should_restart() and np.isfinite(loss).all()
        return [int(passes.all(1).sum()),int(passes.all(1)[loss.argmin()]),int(passes[:,0].sum()),
                float(np.linalg.norm(es.mean@U)**2),float(es.sigma),float(np.min(den))]
    def single(self,es,seed):
        # Draw all 85 coordinates via the full symmetric root. No conditional
        # simulation or K in the data generator. Opposite B uses reflection.
        A=V.T@es.C@V; B=V.T@es.C@U; K=np.linalg.solve(A,B)
        cut=P@es.C@P+Q@es.C@Q
        s0=root(cut);sf=root(es.C);v=es.mean@U
        bias=es.sigma**2*np.sum(es.weights**2)*np.trace(K.T@A@K)
        rng=np.random.RandomState(seed+4132)
        assert np.isclose(1/es.mu_eff,np.sum(es.weights**2))
        rows=[]
        for rep in range(128):
            z=rng.randn(es.lam,85)
            F=es.sigma*z@sf; G=es.sigma*z@s0
            def pick(delta):
                _,r,d=self.scores((es.mean+delta)@P)
                loss=-r+10*(d>.04)
                return loss,np.argsort(loss)[:es.mu]
            L,i=pick(F);M,j=pick(G)
            df=es.weights@F[i];dg=es.weights@G[j]
            y=df@U; y0=dg@U; pred=(df@V)@K
            if rep==0:
                for C,X,loss,expected in [(es.C,F,L,y),((P-Q)@es.C@(P-Q),F@(P-Q),L,-y),(cut,G,M,y0)]:
                    branch=copy.deepcopy(es);branch.C=C
                    branch._evals,branch._evecs=np.linalg.eigh(C);branch._stale=False
                    branch.tell(es.mean+X,loss)
                    assert np.allclose(branch.mean@U,v+expected,atol=1e-11,rtol=0)
            rows.append([v@y,v@pred,(v+ y)@(v+y)/2+(v-y)@(v-y)/2-(v+y0)@(v+y0),pred@pred-bias])
        return np.mean(rows,axis=0).tolist()

def one(panel):
    p=Panel(panel); results=[]
    for seed in range(60201+4*panel,60205+4*panel):
        es=CMAES(85,sigma0=.3,pop_size=20,sigma_max=100.,seed=seed)
        burn=[p.step(es,'free','full') for _ in range(40)]
        fixed=p.single(es,seed)
        rec=dict(seed=seed,panel=panel,single=fixed,warmup=burn,arms={})
        for mode in ('score','norm','full'):
            for arm in ('free','cut'):
                alt=copy.deepcopy(es);alt.best_ever=None
                trace=[p.step(alt,arm,mode)for _ in range(40)]
                _,rho,d=p.scores(alt.best_ever[1][None,:],True)
                rec['arms'][mode+'_'+arm]=dict(trace=trace,held_rank=float(rho[0]),held_density=float(d[0]))
        results.append(rec)
    return results

def aggregate(panels):
    answer={}
    for mode in ['score','norm','full']:
        def metrics(a):
            t=np.asarray(a['trace'])
            return np.array([t[-1,3],a['held_rank'],a['held_density'],t[:,0].sum(),np.sum(np.diff(t[:,1])<0),t[:,5].min()])
        r=np.array([[[metrics(x['arms'][mode+'_'+suffix])for suffix in ['free','cut']]for x in panel]for panel in panels])
        gap=(r[:,:,0]-r[:,:,1]).mean(axis=1)
        answer[mode]=dict(mean_by_arm=r.mean(axis=(0,1)).tolist(),gap=[summary(g)for g in gap.T],
            minima=r[:,:,:,-1].min(axis=(0,1)).tolist(),pass_counts=r[:,:,:,3].sum(axis=(0,1)).tolist(),positive_panels=(gap[:,0]>0).sum().item())
    f=np.array([[x['single'] for x in panel]for panel in panels]).mean(1)
    answer['fixed']=[summary(col)for col in [*f.T,f[:,0]-f[:,1],f[:,2]-f[:,3]]]
    answer['warmup_passes']=sum(r[0]for panel in panels for x in panel for r in x['warmup'])
    return answer

if __name__=='__main__':
    control=sign_test()
    with ProcessPoolExecutor(max_workers=4) as pool:
        panels=list(pool.map(one,range(8)))
    res=aggregate(panels)
    print(control['summary']); print(res)
    dump('paired-summary.json',dict(controls=control['summary'],results=res))
    # Rounded trajectories keep downloads small; summaries use unrounded values.
    for panel in panels:
        for x in panel:
            for tr in [x['warmup']]+[a['trace'] for a in x['arms'].values()]:
                for row in tr:row[3:]=[round(v,7)for v in row[3:]]
    dump('trajectories.json',dict(panels=panels,controls=control['batches']))
