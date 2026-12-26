"""Historical, fixed 10000-representative median versus the complete median."""
from audit_core import np, dataset, weights, val, basis, features, dump, pinned, json
from pathlib import Path
def main():
    db=dataset()
    n=616126
    ix=np.random.RandomState(42).choice(n,10000,replace=False)
    sizes=np.fromfile('orbit-sizes.bin',dtype='<u2')
    assert len(sizes)==n and sizes.sum()==2**32
    small=int(np.sort(sizes[ix])[:5000].sum())
    print('exact accepted mass floor',small,small/2**32)
    t=(np.random.RandomState(42).randint(0,2**32,size=10000,dtype=np.int64)[:,None]>>np.arange(32))&1
    ids=db['knuth_bits'][ix].astype(np.int8)
    X=db['knuth_measures'][ix].astype(float);Y=db['random_measures'].astype(float)
    m,s=db['measure_mean'],db['measure_std']
    u,v=[(features(b,'avg')-m)/s for b in [ids,t]]
    W,order=weights()
    hist=json.loads(pinned('data/jmlr_revision/crossopt_30seed.json','b45f1bb4c37f7a67db1586c8021d27a781f2150f32f37b49a021abcef91b6ca4'))
    logs={(r['variant'],r['seed']):r['final']['np_density']for r in hist.values() if isinstance(r,dict) and 'final'in r}
    recorded=np.array([round(logs[i]*10000)for i in order])
    results=dict(min_numerator=small,reported=recorded.tolist())
    print('logged',int((recorded<=400).sum()))
    for name,a,b in [('stored',X,Y),('rep_only',u,Y),('comparison_only',X,v),('consistent_frozen',u,v)]:
        cut=np.median(abs(val(basis(a),W)),axis=1)
        cnt=(abs(val(basis(b),W))>=cut[:,None]).sum(1)
        results[name]=cnt.tolist()
        print(name,'pass',(cnt.reshape(3,30)<=400).sum(1),'min',min(cnt),'exact',(cnt==recorded).sum(),'maxerr',abs(cnt-recorded).max())
    dump('matched-median.json',results)
if __name__=='__main__':main()
