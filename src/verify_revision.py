"""Inspect the released data or rebuild in a temporary directory. Python 3.11+."""
import argparse, gzip, json, hashlib, subprocess, sys, tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/'data' if HERE.name=='src' else HERE
def locate(name):
    for p in [DATA/name,ROOT/name,HERE/name]:
        if p.is_file():return p
    raise FileNotFoundError(name)
def read(name):
    p=locate(name)
    return json.loads(gzip.decompress(p.read_bytes()) if name.endswith('.gz') else p.read_bytes())

def normalize_lines(raw):
    """Permit checkout CRLF while preserving literal escapes in JSON strings."""
    return raw.replace(b'\r\n',b'\n')

def check_normalization():
    assert normalize_lines(b'a\r\nb\n')==b'a\nb\n'
    assert normalize_lines(b'a\\r\\nb\n')==b'a\\r\\nb\n'
    assert normalize_lines(b'a\rb')!=b'a\nb'
    assert normalize_lines(b'a\r\nc')!=b'a\nb'

def check(data=None):
    check_normalization()
    def obj(n):
        if data is None:return read(n+'.gz' if n=='trajectories.json' else n)
        return json.loads((data/n).read_bytes())
    hist=(locate('orbit-audit.txt') if data is None else data/'orbit-audit.txt').read_text().splitlines()
    rows=[tuple(map(int,s.split())) for s in hist[1:]]
    assert sum(m for n,m in rows)==616126 and sum(n*m for n,m in rows)==2**32
    assert dict(rows)[7680]==509930
    fixed=obj('fixed-audit.json')
    counts={k:sum(it['count42']<=400 for it in fixed[k]) for k in ['stored','column8','rep_only','r42_only','uniform','maximum','frozen_sd']}
    assert list(counts.values())==[44,46,0,32,0,0,0]
    assert min(t['countI']for t in fixed['uniform'])==8630
    assert sum(c<=400 for c in obj('column8.json')['copy9'])==9
    assert sum(c<=400 for c in obj('column8.json')['max_to_both'])==10
    median=obj('matched-median.json')
    assert median['min_numerator']==31369920 and median['stored']==median['reported']
    assert sum(a<=400 for a in median['stored'])==57 and min(median['consistent_frozen'])==2172
    shifts=obj('displacement.json')
    assert shifts['archived_counts']['full']==[22,12,11,0]
    fork=obj('fork-means.json')
    assert len(fork)==32 and not any(a['feasible']for a in fork)
    assert [(a['seed'],a['checkpoint'])for a in fork]==[(a['seed'],a['checkpoint'])for p in shifts['panels'] for a in p]
    traj=obj('trajectories.json');panels=traj['panels']
    assert len(panels)==8 and all(len(p)==4 for p in panels)
    follow=obj('followup.json')
    for panel,fr in zip(panels,follow['rows'],strict=True):
        for state,(s,final,stats) in zip(panel,fr,strict=True):
            assert s==state['seed'] and max(abs(a-b) for a,b in zip(final,state['warmup'][-1]))<1e-6
            assert len(state['arms'])==6 and len(state['warmup'])==40
            assert all(a[0]==0 for a in state['warmup'])
            for arm in state['arms'].values():
                assert len(arm['trace'])==40 and all(t[0]==0 for t in arm['trace'])
    res=obj('paired-summary.json')
    for mode in ['score','norm','full']:
        gap=[sum(s['arms'][mode+'_free']['trace'][-1][3]-s['arms'][mode+'_cut']['trace'][-1][3] for s in panel)/4 for panel in panels]
        assert all(g>0 for g in gap)
        assert abs(sum(gap)/8-res['results'][mode]['gap'][0][0])<1e-6
    assert len(traj['controls'])==64
    for name in ('largest','smallest','first','linear_square','linear_mean','reflected_linear_mean'):
        print(name,res['controls'][name])
    print('fixed vectors',counts,'fork errors',follow['diff'])
    print('Orbit totals, fixed vectors, checked trajectories and follow-up summaries and fork fingerprints passed.')
def rebuild(strict):
    if sys.byteorder!='little':raise RuntimeError('use a little-endian host')
    from audit_core import np, dataset
    with tempfile.TemporaryDirectory()as name:
        p=Path(name)
        def call(*args):subprocess.run(list(args),cwd=p,check=True)
        bits=dataset()['knuth_bits']
        assert bits.shape==(616126,32) and np.isin(bits,[0,1]).all()
        np.packbits(bits.astype(np.uint8),axis=1,bitorder='little').tofile(p/'rep.bin')
        call('g++','-O3','-std=c++17',str(HERE/'orbit_audit.cpp'),'-o',str(p/'audit'))
        with (p/'orbit-audit.txt').open('wb') as out:
            subprocess.run([str(p/'audit'),'rep.bin'],cwd=p,check=True,stdout=out)
        for f in ['fixed_audit.py','matched_median.py','column8.py','paired.py','followup.py','displacement.py','fork_check.py']:
            call(sys.executable,'-B',str(HERE/f))
        check(p)
        if strict:
            names=['orbit-audit.txt','fixed-audit.json','matched-median.json','column8.json','paired-summary.json','trajectories.json','followup.json','displacement.json','fork-means.json']
            for n in names:
                expected=gzip.decompress(locate(n+'.gz').read_bytes()) if n=='trajectories.json' else locate(n).read_bytes()
                actual=(p/n).read_bytes()
                if normalize_lines(expected)!=normalize_lines(actual):
                    raise ValueError('Platform-specific raw output mismatch: '+n)
                print(n,hashlib.sha256(actual).hexdigest())
            print('Matched nine complete artifacts.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Python assertions must be enabled')
    a=argparse.ArgumentParser();a.add_argument('--rebuild',action='store_true')
    a.add_argument('--strict',action='store_true')
    args=a.parse_args()
    if args.rebuild or args.strict:rebuild(args.strict)
    else:check()
