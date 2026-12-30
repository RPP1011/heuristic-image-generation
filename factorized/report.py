"""Summarize the logged trials. Run from factorized/."""
from pathlib import Path
import numpy as np,json
from collections import Counter
def read(p):return json.loads(Path(p).read_text())
q=read('model/quality.json')
old=read('../shoe_generator/run/metrics.json')
def average(rows,name,metric):return float(np.mean([d[name][metric] for x in rows for d in x['draws']]))
s={}
for name in ['full','joint','within_style','separate','real']:
    metrics=['spread','gradient']
    if name!='real':metrics+=['distance']
    if name not in ['real','full']:metrics+=['corr_error']
    s[name]={k:average(old if name=='full' else q,name,k) for k in metrics}
s['matches']=sum(r['exact_matches'] for row in q for r in row['draws'])
s['swaps']={}
for key in q[0]['draws'][0]['swaps']:
    rows=[r['swaps'][key] for row in q for r in row['draws']]
    s['swaps'][key]={k:np.mean([r[k] for r in rows],0).tolist() for k in rows[0]}
for k,v in s.items():
    if k=='swaps':
        for name,obj in v.items():print(name,round(obj['geometry_pass'],3),np.round(obj['response'],2))
    else:print(k,v)
if Path('model/edits.npz').exists():
    data=np.load('model/edits.npz')
    classes=data['keys'][:,0]
    previous=np.repeat(np.arange(6),[24,32,16,24,18,18])
    for k in ('old12','block12','free12','old16','block16','free16','reduced16'):
        n=int(k[-2:])
        if k=='old12':a=np.load('../shoe_disentanglement/refresh.npz')['delta'][:,4,:,:12]
        elif k=='old16':a=np.load('../shoe_disentanglement/extended.npz')['delta']
        elif k=='reduced16':a=np.load('model/capacity.npz')['reduced']
        else:a=data[k]
        labels=previous if k.startswith('old') else classes
        errors=np.abs(a-.6*np.r_[np.eye(n),-np.eye(n)])
        passed=errors.max(-1)<=.15
        rates=[float(passed[labels==i].mean()) for i in range(6)]
        s[k]=dict(total=passed.size,ok=int(passed.sum()),rate=float(passed.mean()),classes=rates,macro=float(np.mean(rates)),
                  per_trait=passed.reshape(-1,n).mean(0).tolist())
        print(k,s[k]['ok'],passed.size,round(passed.mean(),4),round(s[k]['macro'],4),np.round(s[k]['per_trait'],3))
    Path('model/summary.json').write_text(json.dumps(s,indent=2))
