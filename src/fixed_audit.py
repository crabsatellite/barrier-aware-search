"""Paired reassessment of fixed parameter vectors. Run orbit_audit first."""
from audit_core import dataset, np, val, basis, features, weights, perm, dump, Path, hashlib

def all_f(b):
    out=[]
    for i in range(0,len(b),8192):
        t=b[i:i+8192];a=features(t,'avg');u=np.arange(32)
        m=sum(t!=t[:,u^(1<<k)] for k in range(5)).max(axis=1)
        out.append(np.column_stack([a,m]))
    return np.vstack(out)

def main():
    db=dataset()
    b=db['knuth_bits'].astype(np.int8)
    sz=np.fromfile('orbit-sizes.bin',dtype='<u2')
    assert len(sz)==616126 and sz.sum()==2**32 and (7680%sz==0).all()
    assert hashlib.sha256(sz.tobytes()).hexdigest()=='b20cae64cc2bcf1cfb66aef0e453d473f79af74421ced4aa434bcdf178d25c5f'
    legacy=db['knuth_measures'].astype(float),db['random_measures'].astype(float)
    mu,sd=db['measure_mean'],db['measure_std']
    rng=np.random.RandomState(781223)
    q=rng.choice(len(sz),size=32768,replace=True,p=sz.astype(float)/2**32)
    orbit_draw=perm(b[q],rng)
    r42=(np.random.RandomState(42).randint(0,2**32,size=10000,dtype=np.int64)[:,None]>>np.arange(32))&1
    X,Y,Z=map(all_f,[b,r42,orbit_draw])
    W,ids=weights()
    assert W.shape==(90,85)
    mismatch=[(np.abs(v[:,:10]-old*sd-mu)>1e-4).sum(0).tolist() for v,old in zip((X,Y),legacy)]
    result=dict(mismatch=mismatch, paired_size=len(q))
    # A positive and negative control: orientation events and invariant feature checks.
    # The positive control checks a representational shortcut, outside the 85-coefficient family.
    hits=[]
    for side in ['prefix','suffix']:
        for y in (0,1):
            for n in range(5,11):
                ind=(np.arange(n) if side=='prefix' else np.arange(32-n,32))
                hits.append([side,y,n,float(np.mean((b[:,ind]==y).all(1))),float(np.mean((orbit_draw[:,ind]==y).all(1)))])
    result['orientation_controls']=hits
    result['orbit_agreement_by_feature']=(np.abs(X[q]-Z)<1e-9).mean(0).tolist()
    for mode in ['stored','column8','r42_only','rep_only','frozen_sd','uniform','maximum']:
        jj=list(range(10))
        if mode=='maximum':jj[8]=10
        # frozen_sd keeps the archive's affine transformation.
        m,s=(X[:,jj].mean(0),X[:,jj].std(0)+1e-8) if mode in ['uniform','maximum'] else (mu,sd)
        u,v,z=[(a[:,jj]-m)/s for a in (X,Y,Z)]
        if mode=='stored':u,v=legacy
        if mode=='column8':
            u0,v0=[a.copy() for a in legacy]
            u0[:,8]=u[:,8];v0[:,8]=v[:,8];u,v=u0,v0
        if mode=='r42_only':u=legacy[0]
        if mode=='rep_only':v=legacy[1]
        a=basis(u);T=val(basis(v),W)
        paired=mode in ['uniform','maximum','frozen_sd']
        if paired: D=val(basis(z),W)
        out=[]
        for j in range(0,90,3):
            A=np.abs(val(a,W[j:j+3]));med=np.median(A,axis=1)
            for t in range(3):
                h=j+t;cut=med[t];b0=A[t]>=cut
                row=dict(group=ids[h][0],seed=ids[h][1],cut=float(cut),count42=int((np.abs(T[h])>=cut).sum()),representatives=int(b0.sum()))
                if paired:
                    I=np.abs(D[h])>=cut; J=b0[q]
                    row.update(massJ=float(sz[b0].sum()/2**32),countI=int(I.sum()),countJ=int(J.sum()),changes=int((I!=J).sum()),near=int((np.abs(np.abs(D[h])-cut)<1e-9).sum()))
                    assert row['massJ']>=1-308063*7680/2**32
                out.append(row)
        result[mode]=out
        print(mode,'pass42',sum(r['count42']<=400 for r in out),'min',min(r['count42']for r in out))
        if paired:
            print('new',sum(r['countI']<=1310 for r in out),'mins and medians',
             [(k,round(min(r[k]for r in out),5),round(float(np.median([r[k]for r in out])),5))for k in ('massJ','countI','changes')])
        del a
    print('mismatch',mismatch)
    print('controls',[r for r in hits if r[3]>=0.5])
    print('agreement',result['orbit_agreement_by_feature'])
    dump('fixed-audit.json',result)
if __name__=='__main__':
    main()
