"""Fit relative boxes using annotated relationships only. No learned visual embeddings."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlretrieve
from zipfile import ZipFile
import ijson
import numpy as np

URL='https://huggingface.co/datasets/jn12/VisualGenome/resolve/main/relationships.json.zip'
DIGEST='e648867b8087e4aeb10019a959f914e2580909f1c3e50a21b25de8741679182f'

# Lexical normalization. Geometric descriptors are learned separately.
PRED={
 'left':'left of|to the left of|on the left of|to left of',
 'right':'right of|to the right of|on the right of|to right of',
 'above':'above|over|higher than|directly above|flying over|hanging above',
 'below':'below|under|underneath|beneath|lower than|directly under',
 'beside':'beside|by|near|next to|alongside|close to|standing next to|sitting next to',
 'on':'on|on top of|atop|placed on|resting on|sitting on|standing on|lying on|laying on|perched on',
 'inside':'in|inside|inside of|sitting in|lying in|standing in|placed in|contained in',
 'front':'in front of|infront of|ahead of|standing in front of',
 'behind':'behind|in back of|standing behind',
 'hold':'holding|holds|hold|gripping|grasping|carrying|carries|carry',
 'ride':'riding|rides|ride|sitting astride|sitting on top of|sits on|mounted on',
 'wear':'wearing|wears|wear|dressed in',
 'eat':'eating|eats|eat|biting|drinking from',
 'chase':'chasing|chases|following|follows|running after|chase|pursuing',
 'pull':'pulling|pulls|pull|towing|tows|dragging',
 'touch':'touching|touches|leaning against|against|attached to',
}
RELS={v:k for k,words in PRED.items() for v in words.split('|')}
ALIASES={
 'person':'man woman boy girl child kid baby adult rider skier surfer snowboarder player guy lady gentleman pedestrian gentleman biker cyclist skateboarder toddler passenger driver teenager skater batter catcher chef cowboy people individual',
 'car':'automobile sedan taxi cab suv van auto',
 'dog':'puppy canine terrier retriever','cat':'kitten feline kitty','bicycle':'bike cycle',
 'boat':'sailboat ship canoe kayak yacht','airplane':'plane aircraft jet airplane airliner',
 'motorcycle':'motorbike scooter','tv':'television monitor','cup':'mug','couch':'sofa',
 'dining table':'table desk','sports ball':'ball football baseball basketball soccerball tennisball',
 'laptop':'computer notebook','backpack':'rucksack','handbag':'purse','cell phone':'phone cellphone smartphone',
 'horse':'pony','cow':'bull calf','bird':'seagull pigeon duck parrot eagle goose',
 'chair':'stool armchair','truck':'pickup lorry','bottle':'flask','tennis racket':'racket racquet',
 'potted plant':'plant','wine glass':'glass','scissors':'shears','skis':'ski',
}
def lexicon():
    path=Path('phrases.json') if Path('phrases.json').exists() else Path('../phrases.json')
    names=json.loads(path.read_text())['names']
    terms={n:n for n in names}
    for n,words in ALIASES.items():
        assert n in names
        for w in words.split():
            terms.setdefault(w,n)
    for w,n in list(terms.items()):
        terms.setdefault(w+'s',n)
        if w.endswith(('s','sh','ch','x')):terms.setdefault(w+'es',n)
    terms.update({'men':'person','women':'person','children':'person','knives':'knife',
                  'mobile phone':'cell phone','tennis racquet':'tennis racket','hair dryer':'hair drier'})
    return terms


def read_vg():
    path=Path('vg.zip')
    if not path.exists():
        urlretrieve(URL,path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==DIGEST
    terms=lexicon()
    def name(o):
        for w in ([o['name']] if o.get('name') else o.get('names',[])):
            hit=terms.get(w.lower().strip())
            if hit:return hit
    with ZipFile(path) as z, z.open('relationships.json') as f:
        for scene in ijson.items(f,'item'):
            i=scene['image_id']
            seen=set()
            for r in scene['relationships']:
                pred=RELS.get(r['predicate'].lower().strip())
                if not pred:continue
                s,t=r['subject'],r['object']
                a,b=name(s),name(t)
                if not (a and b) or min(s['w'],s['h'],t['w'],t['h'])<5:continue
                key=(s['object_id'],t['object_id'],pred)
                if key in seen or key[0]==key[1]:continue
                seen.add(key)
                dx=(2*(s['x']-t['x'])+s['w']-t['w'])/(s['w']+t['w'])
                dy=(2*(s['y']-t['y'])+s['h']-t['h'])/(s['h']+t['h'])
                ratio=.5*np.log(s['w']*s['h']/(t['w']*t['h']))
                yield [i,a,b,pred,round(dx,5),round(dy,5),round(float(ratio),5)]


def stats(samples):
    x=np.asarray(samples)
    med=np.median(x,axis=0)
    return [len(x),*np.round(med,5).tolist()]


def fit(rows):
    bins=defaultdict(list)
    for _,a,b,r,x,y,z in rows:
        for key in ['*',r,a+'|'+b,r+'|'+a+'|'+b]:
            bins[key].append([abs(x),y,z])
    return {k:stats(v) for k,v in sorted(bins.items()) if '|' not in k or len(v)>=4}


def estimate(model,a,b,r):
    pair=model.get(a+'|'+b,model['*'])
    pred=model.get(r,model['*'])
    specific=model.get(r+'|'+a+'|'+b)
    if r=='*':
        return pair[1:]
    # A noun pair supplies size evidence. Relations govern relative offsets.
    scale=min(.65,pair[0]/(pair[0]+18)) if a+'|'+b in model else 0
    base=np.array(pred[1:])
    base[2]=(1-scale)*base[2]+scale*pair[3]
    if specific is not None:
        alpha=specific[0]/(specific[0]+12)
        base=alpha*np.array(specific[1:])+(1-alpha)*base
    return base


def evaluate(model,rows,known):
    # Absolute separation on x avoids scoring arbitrary mirror choices.
    data=defaultdict(list)
    for i,a,b,r,x,y,z in rows:
        obs=np.array([abs(x),y,z])
        loss=[np.abs(np.array(v)-obs) for v in [model['*'][1:],estimate(model,a,b,'*'),estimate(model,a,b,r)]]
        for kind in ['all',r,'seen' if (a,b) in known else 'unseen']:
            data[kind].append((i,loss))
    result={}
    for name,vals in sorted(data.items()):
        ids,arr=zip(*vals)
        m=np.array(arr).mean(0)
        rates=m.mean(1)
        out=dict(n=len(vals),images=len(set(ids)),global_mae=rates[0],nouns_mae=rates[1],relation_mae=rates[2],
                 noun_axes=m[1].tolist(),relation_axes=m[2].tolist())
        if name in ('all','seen','unseen'):
            diff=np.array(arr).mean(2)
            idx=np.unique(ids,return_inverse=True)[1]
            total=np.bincount(idx,weights=diff[:,2]-diff[:,1])
            count=np.bincount(idx)
            rng=np.random.default_rng(193)
            change=[]
            for _ in range(50):
                sel=rng.integers(len(total),size=(100,len(total)))
                change.extend(total[sel].sum(1)/count[sel].sum(1))
            out['interval']=np.percentile(change,[2.5,97.5]).tolist()
        result[name]=out
    return result


def main():
    target=Path('relations.jsonl')
    if not target.exists():
        with open('relations.tmp','w') as f:
            for row in read_vg():
                print(json.dumps(row),file=f)
        Path('relations.tmp').replace(target)
    train,test=[],[]
    for line in target.read_text().splitlines():
        r=json.loads(line)
        (test if r[0]%5==0 else train).append(r)
    model=fit(train)
    test_report=evaluate(model,test,{(r[1],r[2]) for r in train})
    meta=dict(n=len(train),images=len(set(r[0] for r in train)),stats=model,lex=lexicon(),relations=RELS)
    Path('model.json').write_text(json.dumps(meta,sort_keys=True,separators=(',',':'))+'\n')
    Path('geometry.json').write_text(json.dumps(test_report,indent=1)+'\n')
    print('rows',len(train),len(test),'bins',len(model))
    print({r:model.get(r) for r in PRED})
    print(test_report['all'],test_report['unseen'])


if __name__=='__main__':
    main()
