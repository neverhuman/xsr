"""Pause statistics of passage renders: silent gaps >= 60 ms (frame RMS < peak - THR dB, 10 ms frames;
THR from the environment, default 45). Leading and trailing silence are ignored.

For each passage with P paragraph breaks and S sentence ends, the P longest gaps are taken as paragraph
pauses (`top_par`) and the next S as sentence pauses (`next_sent`); values are means over passages and seeds.

Usage: eval_v4_pause_stats.py ROOT SYSTEM [SYSTEM ...]
  ROOT holds items_passages.json and ROOT/SYSTEM/s{0,1}/<id>.wav (as written by render_bundle_cli.py);
  writes ROOT/pause_stats_passages[_thrNN].json.
"""
import json, os, sys, re, numpy as np, soundfile as sf
R=sys.argv[1].rstrip('/')+'/'
items={it['id']:it['text'] for it in json.load(open(R+'items_passages.json'))}
def gaps(p):
    y,sr=sf.read(p,dtype='float32'); h=sr//100
    e=np.sqrt(np.mean(y[:len(y)//h*h].reshape(-1,h)**2,1)+1e-12); db=20*np.log10(e)
    sil=db<db.max()-float(os.environ.get("THR","45")); out=[]; i=0
    # ignore lead/trail
    v=np.where(~sil)[0]; a,b=v[0],v[-1]
    i=a
    while i<b:
        if sil[i]:
            j=i
            while j<b and sil[j]: j+=1
            if j-i>=6: out.append((j-i)*10)
            i=j
        else: i+=1
    return out, len(y)/sr
res={}
for sysn in sys.argv[2:]:
    rows=[]
    for s in ('s0','s1'):
        for pid,t in items.items():
            g,dur=gaps(f'{R}{sysn}/{s}/{pid}.wav')
            npar=t.count('\n\n'); nsent=len(re.findall(r'[.!?]["\')]?\s',t))
            ncomma=t.count(',')
            gs=sorted(g,reverse=True)
            rows.append(dict(dur=dur,n_gaps=len(g),gaps_per_min=60*len(g)/dur,mean_gap=float(np.mean(g)) if g else 0,
                p90_gap=float(np.percentile(g,90)) if g else 0,max_gap=max(g) if g else 0,
                top_par=float(np.mean(gs[:npar])) if npar and len(gs)>=npar else None,
                next_sent=float(np.mean(gs[npar:npar+nsent])) if len(gs)>=npar+nsent else None,
                n_sent_bound=nsent+npar,n_comma=ncomma))
    f=lambda k:float(np.nanmean([r[k] for r in rows if r[k] is not None]))
    res[sysn]={k:f(k) for k in ('dur','n_gaps','gaps_per_min','mean_gap','p90_gap','max_gap','top_par','next_sent','n_sent_bound','n_comma')}
    print(sysn,{k:round(v,1) for k,v in res[sysn].items()})
thr=os.environ.get('THR','45')
out=R+('pause_stats_passages.json' if thr=='45' else f'pause_stats_passages_thr{thr}.json')
json.dump(res,open(out,'w'),indent=1)
print('wrote',out)
