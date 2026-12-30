"""Exploratory composition audit. Fixed, manually coded subsets of prompts.json."""
from build import packed
from analyze import read, summary
from pathlib import Path
import json
import numpy as np

# Distinct COCO classes explicitly mentioned in the captions. Only visible objects
# are intended, not e.g. the teddy bear shape of the cake in caption 64.
LABELS={
    2:'person|dog|chair',3:'person|dog|tv',6:'fire hydrant|car',9:'person|bicycle',
    11:'dog|bicycle',12:'elephant|bottle',13:'dog|bottle',14:'tv|bottle',15:'suitcase|bottle',
    16:'laptop|book',17:'dog|bed|laptop',19:'laptop|cup',20:'person|bench',
    23:'dog|person|bench',24:'bird|person|chair',25:'cat|chair',26:'dog|chair',
    27:'person|chair',28:'person|clock',32:'cat|suitcase',34:'cat|bed|teddy bear',
    35:'cat|sink',36:'person|horse',37:'person|horse',38:'person|horse',39:'person|horse',
    42:'person|elephant',45:'zebra|giraffe',48:'person|airplane',53:'person|bus',
    54:'person|bus',56:'person|train',62:'person|pizza',71:'person|sports ball',
    73:'toilet|sink',75:'person|suitcase',77:'person|tie',78:'person|sports ball',
    92:'person|kite'
}
# "On", seated or riding. Check just the necessary vertical arrangement of centers.
ABOVE={2:'person|chair',9:'person|bicycle',20:'person|bench',23:'person|bench',
       24:'person|chair',25:'cat|chair',26:'dog|chair',27:'person|chair',
       32:'cat|suitcase',34:'cat|bed',35:'cat|sink',38:'person|horse',
       39:'person|horse',42:'person|elephant'}

def main():
    prompts=read('prompts')
    with packed('archive') as a:
        det=json.load(a.extractfile('detections.json'))
        plans={r['key']:r['program'] for r in map(json.loads,a.extractfile('traces.jsonl')) if r['method']=='detail'}
    methods='contact grid regions detail remix source reference'.split()
    result={}
    def judge(record,labels,threshold,order):
        names=labels.split('|')
        if not all(record.get(n,[0])[0]>=threshold for n in names):return False
        if not order:return True
        a,b=[record[n] for n in names]
        return a[2]+a[4]<b[2]+b[4]
    for key,subset in [('cooccurrence',LABELS),('vertical_order',ABOVE)]:
        keys=[f'{i:02d}-{s}' for i in subset for s in (0,1)]
        order=key=='vertical_order'
        res=result[key]=dict(draws=len(keys),thresholds=[.3,.5,.7])
        by_method={}
        res['visible']={}
        for m in methods:
            res['visible'][m]=sum(judge(det[m+'/'+k],subset[int(k[:2])],.5,False) for k in keys)
            x=np.array([[judge(det[m+'/'+k],subset[int(k[:2])],t,order) for t in res['thresholds']] for k in keys])
            res[m]=x.sum(0).tolist()
            by_method[m]=x[:,1].reshape(-1,2).mean(1)
        for m in ('reference','contact','source'):
            res['detail_minus_'+m]=summary(by_method['detail']-by_method[m])
        rows=[]
        for k in keys:
            i=int(k[:2])
            plan=plans[k]
            labels=subset[i]
            names={o['name'] for o in plan['objects']}
            missing=sorted(set(labels.split('|'))-names)
            success=[m for m in methods if judge(det[m+'/'+k],labels,.5,order)]
            unseen={m:[n for n in labels.split('|') if det[m+'/'+k].get(n,[0])[0]<.5] for m in methods}
            rows.append(dict(unseen=unseen,key=k,text=prompts[i]['text'],required=labels,missing=missing,passed=success))
        res['planned']=sum(not r['missing'] for r in rows)
        res['detail_pass_given_planned']=sum(not r['missing'] and 'detail' in r['passed'] for r in rows)
        print(key,res)
        res['examples']=rows
    Path('composition.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
