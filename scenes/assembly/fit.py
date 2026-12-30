"""Small supervised segmentation set. Only stroke IDs, no destination geometry."""
from statistics import median
import json
from pathlib import Path
# Each row is source noun, program variant, then one or two stroke groups.
LABELS={
    'wheels':[
        ('car',0,[0],[1]),('car',1,[0],[1]),('truck',0,[1],[4]),
        ('bus',1,[0],[1]),('bus',2,[5],[6]),('ambulance',2,[1],[2]),
        ('skateboard',1,[1],[2]),('van',0,[2],[3]),('police car',2,[2],[1])],
    'wings':[
        ('butterfly',0,[1],[2]),('butterfly',1,[3],[2]),('butterfly',2,[1],[2]),
        ('bird',0,[2],[3]),('bat',0,[3],[2]),('bat',1,[2],[1]),('angel',1,[5],[6])],
    'ears':[
        ('rabbit',0,[2],[1]),('rabbit',1,[1],[2]),('rabbit',2,[1,4],[2,3]),
        ('cat',0,[2],[1]),('pig',2,[4],[5]),('panda',1,[1],[2])],
    'smile':[('smiley face',i,[1,2,3]) for i in range(3)]+[
        ('face',0,[1,2,3,4]),('face',1,[0,1,2,3])],
    'handle':[('mug',0,[2]),('mug',1,[1,2]),('mug',2,[1]),
              ('coffee cup',0,[1,2]),('coffee cup',1,[1,2]),('coffee cup',2,[2])],
    'dial':[('clock',i,[1,2,3]) for i in range(3)]+[('alarm clock',1,[5,6])]
}

def bbox(strokes):
    coords=[(x,y) for st in strokes for x,y in zip(st[::3],st[1::3])]
    x,y=zip(*coords)
    return min(x),min(y),max(x)-min(x),max(y)-min(y)

def learn(programs):
    result={}
    for role,rows in LABELS.items():
        examples=[]
        for name,view,*groups in rows:
            strokes=programs[name][view]['strokes']
            ids=sum(groups,[])
            assert len(set(ids))==len(ids)
            x,y,w,h=bbox(st for j,st in enumerate(strokes) if j not in ids)
            features=[]
            for group in groups:
                a,b,c,d=bbox(strokes[j] for j in group)
                assert min(w,h,c,d)>0
                features.append([(a+c/2-x)/w,(b+d/2-y)/h,c/w,d/h])
            examples.append(dict(name=name,view=view,groups=groups,features=features))
        rules=[]
        for observations in zip(*(r['features'] for r in examples)):
            u,v,w,h=[median(col) for col in zip(*observations)]
            # Infer an interior overlay or which of four sides to join.
            delta=[.5-u,.5-v,u-.5,v-.5]
            side='inside' if max(delta)<.36 else ['left','top','right','bottom'][delta.index(max(delta))]
            rules.append(dict(side=side,box=[round(a,5) for a in [u,v,w,h]]))
        result[role]=dict(rules=rules,examples=examples)
    return result

if __name__=='__main__':
    from build import read
    model=learn({**read('base')['programs'],**read('extra')})
    for k,v in model.items():print(k,v['rules'])
    Path('parts.json').write_text(json.dumps(model,indent=1)+'\n')
