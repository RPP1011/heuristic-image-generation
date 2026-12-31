"""Does a held-out silhouette predict a caption cue within its category?"""
from collections import defaultdict
import numpy as np
from pathlib import Path
import re,json,zipfile,sys
from report import read,interval
from scipy.stats import rankdata

def measure():
    import fit
    with zipfile.ZipFile('anno.zip') as z:
        data=json.load(z.open('annotations/instances_val2017.json'))
        names={c['id']:c['name'] for c in data['categories']}
        dims={im['id']:(im['width'],im['height']) for im in data['images']}
        by=defaultdict(dict)
        for r in data['annotations']:
            if r['iscrowd'] or r['area']<=2400:continue
            x,y,w,h=r['bbox']
            i=r['image_id']
            W,H=dims[i]
            if min(w,h)<=32 or min(x,y,W-x-w,H-y-h)<=1.5:continue
            # One foreground per class and image, taking the largest when ambiguous.
            group=by[names[r['category_id']]]
            if i not in group or group[i]['area']<r['area']:group[i]=r
        caps=defaultdict(list)
        for r in json.load(z.open('annotations/captions_val2017.json'))['annotations']:
            caps[r['image_id']].append(r['caption'].lower())
    rx=[re.compile(r'\b('+'|'.join(v.split())+r')\b') for v in fit.CUES.values()]
    result={}
    def assess(k,bank,labels):
        rows=list(by[k].values())
        values=[]
        test=[]
        for r in rows:
            q,_=fit.vector(r)
            near=fit.nearest(q,bank).argsort()[:32]
            values.append(labels[near].sum(0))
            test.append([int(any(p.search(t) for t in caps[r['image_id']])) for p in rx])
        result[k]=dict(n=len(rows),effects={})
        for cue,score,tag in zip(fit.CUES,np.array(values).T,np.array(test).T):
            pos=tag.sum()
            neg=len(rows)-pos
            if min(pos,neg)<10:continue
            auc=(rankdata(score)[tag>0].sum()-pos*(pos+1)/2)/(pos*neg)
            result[k]['effects'][cue]=[int(pos),round(float(auc),5)]
    before=Path('model.json').read_bytes()
    fit.main(assess)
    assert before==Path('model.json').read_bytes()
    Path('validation.json').write_text(json.dumps(result,indent=1)+'\n')
def summary():
    results=read('validation')
    cues=defaultdict(list)
    scores=[];groups=[]
    for n,(k,v) in enumerate(results.items()):
        for cue,(num,auc) in v['effects'].items():
            cues[cue].append(auc)
            scores.append(auc);groups.append(n)
    print(sum(v['n'] for v in results.values()),'validation masks',len(scores),'eligible tests',len(set(groups)),'categories')
    print('macro AUC clustered by category',interval(np.array(scores),np.array(groups)))
    for k,v in sorted(cues.items()):print(k,len(v),round(np.mean(v),4))
if __name__=='__main__':
    if '--measure' in sys.argv:measure()
    summary()
