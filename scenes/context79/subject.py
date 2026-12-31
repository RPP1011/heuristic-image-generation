"""Object inference without rendering or any access to held-out pixels."""
import json,zipfile,sys,re,numpy as np
from collections import defaultdict,Counter
from pathlib import Path
from context import Context,additions
from motif import terms,ALIASES
from neighbors import corpus
from fit import tokens

def evaluate():
    db=corpus();engine=Context()
    other={r['image'] for g in ['natural','holdout'] for r in json.loads(Path(g+'.json').read_text()) if 'image' in r}
    with zipfile.ZipFile('anno.zip') as z:
        ann=json.load(z.open('annotations/instances_val2017.json'))
        cap=json.load(z.open('annotations/captions_val2017.json'))
    captions={}
    for r in sorted(cap['annotations'],key=lambda r:r['id']):
        if r['image_id'] not in other:captions.setdefault(r['image_id'],r)
    assert not set(captions)&set(map(int,db.ids))
    area={q['id']:q['width']*q['height'] for q in ann['images']}
    labels=defaultdict(dict)
    for r in ann['annotations']:
        i=r['image_id'];c=db.labels[r['category_id']]
        if not r['iscrowd'] and r['area']>=.003*area[i]:
            labels[i][c]=max(labels[i].get(c,0),r['area'])
    vocab=set(db.labels.values())
    patterns={c:re.compile(r'\b(?:'+'|'.join(re.escape(w) for w in [c]+ALIASES.get(c,'').split())+r')(?:s|es)?\b',re.I) for c in vocab}
    def literal(text):
        q,_=engine.rewrite(text)
        return [r['name'] for r in terms(engine.lib.planner,q)[0] if r['word']]
    result=[]
    for i in sorted(captions):
        if not labels[i]:continue
        row=captions[i];text=row['caption']
        named=literal(text)
        s=db.infer(text)
        record=dict(image=i,caption=row['id'],truth=sorted(labels[i]),named=sorted(set(named)&vocab),
                    add=additions(s,named,engine.lib.db,text))
        # Remove all aliases for the largest named non-human subject.
        candidates=[k for k in named if k in labels[i] and k!='person']
        if candidates:
            c=max(candidates,key=labels[i].get)
            masked=patterns[c].sub(' ',text)
            left=literal(masked)
            if c not in left and len(tokens(masked))>=2:
                record['hidden']=c
                for k,shuffle in [('matched',False),('shuffled',True)]:
                    p=db.infer(masked,shuffle)
                    ranked=[r['name'] for r in p['classes'] if r['name'] not in left and r['name']!='person']
                    record[k]=dict(top=ranked[:3],added=additions(p,left,engine.lib.db,masked))
        result.append(record)
        if len(result)%1000==0:print(len(result),flush=True)
    Path('subject_rows.json').write_text(json.dumps(result,separators=(',',':'))+'\n')

def report():
    rows=json.loads(Path('subject_rows.json').read_text())
    out=dict(n=len(rows))
    for m in ['named','expanded','add']:
        a=b=c=0
        for r in rows:
            pred=set(r['named']+r['add'] if m=='expanded' else r[m])
            truth=set(r['truth'])
            a+=len(pred&truth);b+=len(pred);c+=len(truth)
        out[m]=dict(found=a,total=b,truth=c,precision=round(a/max(b,1),5),recall=round(a/c,5),f1=round(2*a/(b+c),5))
    hidden=[r for r in rows if 'hidden' in r]
    majority=Counter(r['hidden'] for r in hidden).most_common(1)[0]
    out.update(hidden=len(hidden),majority=majority)
    for m in ['matched','shuffled']:
        out[m]=dict(first=sum(r['hidden'] in r[m]['top'][:1] for r in hidden),
                    three=sum(r['hidden'] in r[m]['top'] for r in hidden),
                    accepted=sum(r['hidden'] in r[m]['added'] for r in hidden),
                    proposals=sum(len(r[m]['added']) for r in hidden))
    rng=np.random.default_rng(7934)
    d=np.array([int(r['hidden'] in r['matched']['top'][:1])-int(r['hidden'] in r['shuffled']['top'][:1]) for r in hidden])
    boot=np.array([rng.choice(d,(100,len(d))).mean(1) for _ in range(100)]).ravel()
    out['first_difference']=np.round([d.mean(),*np.percentile(boot,[2.5,97.5])],6).tolist()
    Path('subject.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    if '--report' not in sys.argv:evaluate()
    report()
