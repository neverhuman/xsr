"""Across-seed F0 contour correlation for the same text: F0 (pyworld dio+stonemask, 5 ms) in semitones,
voiced frames only, resampled to 200 points along the voiced-frame index; Pearson r per item and seed pair; median.

Usage: eval_v4_seed_corr.py NAME=DIR_S0,DIR_S1[,DIR_S2] [NAME=... ...]  (same <id>.wav names in every dir)
"""
import sys, glob, os, itertools, numpy as np, soundfile as sf, pyworld as pw
from concurrent.futures import ProcessPoolExecutor
def contour(p):
    y,sr=sf.read(p,dtype='float64'); y=np.ascontiguousarray(y[::3]); sr//=3
    f0,t=pw.dio(y,sr,f0_floor=70,f0_ceil=500,frame_period=5.0); f0=pw.stonemask(y,f0,t,sr)
    v=f0[f0>0]
    if len(v)<20: return None
    st=12*np.log2(v/100.0)
    return np.interp(np.linspace(0,len(st)-1,200),np.arange(len(st)),st)
def item(args):
    dirs,uid=args
    cs=[contour(os.path.join(d,uid)) for d in dirs]
    return [float(np.corrcoef(a,b)[0,1]) for a,b in itertools.combinations(cs,2) if a is not None and b is not None]
if __name__=='__main__':
    for spec in sys.argv[1:]:
        name,dirs=spec.split('=',1); dirs=dirs.split(',')
        uids=sorted(f for f in os.listdir(dirs[0]) if f.endswith('.wav'))
        with ProcessPoolExecutor(8) as ex: rs=[r for x in ex.map(item,[(dirs,u) for u in uids]) for r in x]
        print(f"{name}: median r {np.median(rs):.3f} mean {np.mean(rs):.3f} (n pairs {len(rs)})",flush=True)
