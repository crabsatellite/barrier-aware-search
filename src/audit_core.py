"""Shared numerical definitions for the revised, finite representation audit."""
import os, io, gzip, hashlib, json
from pathlib import Path
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np

def pinned(path, expected):
    # Accept a checked-out public repo or a flat folder with the four fixed inputs.
    a=Path(__file__).resolve().parent
    fp=next(p for p in (a/Path(path).name, a.parent/path, a/path) if p.is_file())
    raw=fp.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        # Git for Windows may have expanded line endings on checkout.
        if not path.endswith((".py",".json")): raise ValueError(path)
        raw=raw.replace(b"\r\n",b"\n")
        if hashlib.sha256(raw).hexdigest()!=expected: raise ValueError(path)
    return raw
ms=pinned('src/measures.py','9a1acc15fc2a419e9b486084ca69aa526f95eea3feabf43d43447e036dbbc883').decode()
cs=pinned('src/search.py','30acd9bd2d976df55ce7e98c701ce6ce658a8a937fc71db80c8d4341c2a412a7').decode()
# Read the unmodified CPU routines without importing the optional torch backend.
env=dict(np=np,gzip_mod=gzip)
exec(ms[ms.index('def _extract_bits'):ms.index('def genome_dim')],env)
exec(cs[cs.index('class CMAES:'):cs.index('# -- checkpoint')],env)
CMAES=env['CMAES']
compute_measures_batch=env['compute_measures_batch']
def dataset():
    return np.load(io.BytesIO(pinned('data/search_features.npz','a97441f279c1b65a249e119ead12b6b0cc013c8fd80532b823a04149bcbb3b43')),allow_pickle=False)

def features(bits,mode):
 vals=bits.astype(np.int64)@(1<<np.arange(32,dtype=np.int64))
 f=compute_measures_batch(vals)
 assert np.array_equal(f[:,8],f[:,9])
 if mode=='max':
  idx=np.arange(32)
  f[:,8]=sum(bits!=bits[:,idx^(1<<j)] for j in range(5)).max(1)
 return f
def ranks(x):
 if x.ndim==1:x=x[None,:]
 n=x.shape[1];order=x.argsort(axis=1);s=np.take_along_axis(x,order,1)
 enter=np.concatenate([np.ones((len(x),1),bool),s[:,1:]!=s[:,:-1]],1)
 a=np.arange(n)
 left=np.maximum.accumulate(enter*a,axis=1)
 end=np.concatenate([enter[:,1:],np.ones((len(x),1),bool)],1)
 right=np.minimum.accumulate(np.where(end,a,n)[:,::-1],axis=1)[:,::-1]
 y=np.empty_like(s,dtype=float);np.put_along_axis(y,order,(left+right-(n-1))*.5,1)
 return y/np.maximum(1e-16,np.linalg.norm(y,axis=1,keepdims=True))
def basis(z):
 i,j=np.triu_indices(10)
 return z,np.concatenate([z,z[:,i]*z[:,j]],1)
def val(B,w):
 z,L=B
 v=w[:,:65]@L.T
 for j in range(10):
  v+=w[:,65+j,None]*np.maximum(0,z[:,j]-w[:,75+j,None])
 return v
def share(w):
 i,j=np.triu_indices(10);a=abs(w[:,:10])+abs(w[:,65:75])
 for k in range(10):
  a[:,k]+=abs(w[:,10:65])@((i==k)*.5+(j==k)*.5)
 return a/a.sum(1,keepdims=True)
def poly(b):
 t=b.astype(float);i,j=np.triu_indices(32)
 x=np.concatenate([t,t[:,i]*t[:,j]],1)
 z=x@np.linalg.solve(x.T@x+1e-6*np.eye(x.shape[1]),x.T)
 return z
def matrix():
 # 11 score-neutral columns if standardized mean sensitivity is exactly duplicated
 i,j=np.triu_indices(10)
 idx={(a,b):10+k for k,(a,b) in enumerate(zip(i,j))}
 groups=[(8,9)]+[(idx[a,8],idx[a,9]) for a in range(8)]+[(idx[8,8],idx[8,9],idx[9,9])]
 u=[]
 for g in groups:
  for l in range(1,len(g)):
   t=np.zeros(85);t[list(g[:l])]=1;t[g[l]]=-l;u.append(t/np.linalg.norm(t))
 u=np.array(u).T;return u,u@u.T
def perm(b,rng):
 v=np.arange(32);ret=np.empty_like(b)
 for k,x in enumerate(b):
  order=rng.permutation(5);num=rng.randint(32)
  idx=sum(((v>>p)&1)<<j for j,p in enumerate(order))^num
  ret[k]=x[idx]^rng.randint(2)
 return ret

def dump(name,obj):
    Path(name).write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding='utf8')
def weights():
    raw=json.loads(pinned('data/jmlr_revision/crossopt_30seed.json','b45f1bb4c37f7a67db1586c8021d27a781f2150f32f37b49a021abcef91b6ca4'))
    groups=['full','sep','isotropic']
    runs=sorted([r for r in raw.values() if isinstance(r,dict) and r.get('variant') in groups],key=lambda r:(groups.index(r['variant']),r['seed']))
    assert all(sum(r['variant']==g for r in runs)==30 for g in groups)
    return np.asarray([r['genome'] for r in runs]),[(r['variant'],r['seed']) for r in runs]
