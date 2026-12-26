"""Single-column interventions with their units explicit."""
from audit_core import np, dataset, weights, val, basis, dump

def main():
    db=dataset()
    X,Y=db['knuth_measures'].astype(float),db['random_measures'].astype(float)
    W,ids=weights(); out={}
    for treatment in ['copy9','max_to_both','raw_avg_keep_scale8']:
        a,b=X.copy(),Y.copy()
        rng=np.random.RandomState(42)
        t=(rng.randint(0,2**32,size=len(Y),dtype=np.int64)[:,None]>>np.arange(32))&1
        m,s=db['measure_mean'],db['measure_std']
        for tab,h in [(db['knuth_bits'],a),(t,b)]:
            v=sum(tab!=tab[:,np.arange(32)^(1<<i)] for i in range(5))
            if treatment=='copy9': h[:,8]=h[:,9]
            elif treatment=='max_to_both': h[:,8]=(v.max(1)-m[8])/s[8]
            else: h[:,8]=(v.mean(1)-m[8])/s[8]
        A=basis(a);B=val(basis(b),W);ns=[]
        for i in range(0,90,3):
            med=np.median(abs(val(A,W[i:i+3])),axis=1)
            ns.extend((abs(B[i:i+3])>=med[:,None]).sum(1).tolist())
        out[treatment]=ns;del A
        print(treatment,(np.reshape(ns,(3,30))<=400).sum(1).tolist())
    print('scale8/9',m[8:10],s[8:10])
    dump('column8.json',out)
if __name__=='__main__':main()
