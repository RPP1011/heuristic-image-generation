"""Exploratory contrast of caption-aware matching against geometry and activity alone."""
from report import interval,read
from analysis import describe
import numpy as np
import json
from pathlib import Path

def compare():
    props=read('focus')
    scores={(r['method'],r['key']):r for r in read('focus_scores')+read('words_scores')}
    boxes={**read("focus_boxes"),**read("words_boxes")}
    hashes={**read("focus_hashes"),**read("words_hashes")}
    traces={**read("focus_trace"),**read("words_trace")}
    keys=sorted(hashes['words'])
    assert len(keys)==192
    data={}
    out=dict(sources=describe(traces['words']))
    names=['person','props','both','caption','align','aesthetic','diversity']
    for m in ['tailor','words']:
        z=[]
        for i,k in enumerate(keys):
            r=scores[m,k];b=boxes[m+'/'+k]
            a=props[i//2]['props']
            assert set(b)==set(['person']+a)
            person=b['person'][0]>=.5
            found=all(b[q][0]>=.5 for q in a)
            z.append([person,found,person and found,r['rank']==1,r['align'],r['aesthetic'],scores[m,k[:-1]+'0']['seed_distance']])
        X=data[m]=np.array(z,float)
        out[m]={name:(int(v[:128].sum()) if j in [1,2] else int(v.sum()) if j in [0,3] else float(v.mean())) for j,(name,v) in enumerate(zip(names,X.T))}
    out['changed_images']=sum(hashes['words'][k][0]!=hashes['tailor'][k][0] for k in keys)
    out['change']={}
    for j,(name,v) in enumerate(zip(names,(data['words']-data['tailor']).T)):
        if j in [1,2]:v=v[:128]
        out['change'][name]=interval(v,np.arange(len(v))//2,True,cut=64)
    print(out)
    Path('contrast.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':compare()
