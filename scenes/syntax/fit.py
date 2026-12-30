"""Extract relation-conditioned geometry from COCO training annotations."""
import re,zipfile,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np

# These are token aliases and linker detection rules. No offset or axis labels.
ALIASES={'man':'person','woman':'person','men':'person','people':'person','girl':'person','boy':'person',
         'child':'person','children':'person','lady':'person','player':'person','dog':'dog','kitten':'cat',
         'puppy':'dog','table':'dining table','bike':'bicycle','motorbike':'motorcycle','sofa':'couch',
         'television':'tv','phone':'cell phone','ball':'sports ball','plant':'potted plant',
         'truck':'truck','racket':'tennis racket','tennis racquet':'tennis racket','bat':'baseball bat',
         'wine bottle':'bottle','plane':'airplane','aircraft':'airplane','plate':'plate','purse':'handbag'}
LINKS={
    'left of':['left of','left side of'], 'right of':['right of','right side of'],
    'above':['above'], 'below':['below','beneath'], 'under':['under','underneath'],
    'over':['over'], 'on top of':['on top of','atop'], 'on':['on','upon'],
    'near':['close to','by','near'], 'beside':['next to','beside','alongside','adjacent to'],
    'in front of':['in front of','in front'], 'behind':['behind'],
    'inside':['inside','in','within'], 'with':['with'], 'holding':['holding','holds','carrying','carries'],
    'riding':['riding','rides'], 'against':['against'], 'around':['around','surrounding'],
    'facing':['facing','faces'], 'and':['and']}
PHRASES={t:name for name,words in LINKS.items() for t in words}
LINK=re.compile(r'\b('+'|'.join(sorted(PHRASES,key=lambda s:-len(s)))+r')\b')
def lexicon(names):
    lex={v:v for v in sorted(names)}
    lex.update({a:b for a,b in ALIASES.items() if b in lex})
    for k,v in list(lex.items()):
        lex.setdefault(k+('es' if k.endswith(('s','ch','x')) else 's'),v)
    return lex,re.compile(r'\b('+'|'.join(map(re.escape,sorted(lex,key=lambda s:-len(s))))+r')\b')

def triples(text,lex,pattern):
    text=text.lower().replace('-',' ')
    nouns=list(pattern.finditer(text))
    for a,b in zip(nouns,nouns[1:]):
        u,v=lex[a[0]],lex[b[0]]
        if u==v:continue
        found=list(LINK.finditer(text,a.end(),b.start()))
        if not found:continue
        yield u,PHRASES[found[-1][0]],v

def vector(a,b):
    x,y,w,h=a;u,v,s,t=b
    # x and y point from the second subject to the first.
    return ((2*x+w-2*u-s)/(w+s),(2*y+h-2*v-t)/(h+t),math.log(max(w,h)/max(s,t)))

def summarize(rows):
    a=np.array(rows)
    return dict(n=len(a),median=np.median(a,axis=0).round(4).tolist(),
        absolute=np.median(abs(a),axis=0).round(4).tolist(),
        positive=(a>0).mean(axis=0).round(4).tolist())

def main():
    import ijson
    with zipfile.ZipFile('anno.zip') as z:
        def items(which,key='annotations'):
            with z.open('annotations/'+which+'_train2017.json') as f:
                yield from ijson.items(f,key+'.item',use_float=True)
        names={a['id']:a['name'] for a in items('instances','categories')}
        lex,pattern=lexicon(names.values())
        boxes=defaultdict(dict)
        for r in items('instances'):
            if r['iscrowd']:continue
            name=names[r['category_id']]
            q=boxes[r['image_id']]
            box=r['bbox'];w,h=box[2:]
            if min(w,h)<10:continue
            if name not in q or w*h>q[name][2]*q[name][3]:q[name]=box
        observed=set();pairs=set();stats=defaultdict(list);base=defaultdict(list)
        for r in items('captions'):
            i=r['image_id'];q=boxes.get(i,{})
            if len(q)<2:continue
            for a,rel,b in triples(r['caption'],lex,pattern):
                if a not in q or b not in q or (i,a,rel,b) in observed:continue
                observed.add((i,a,rel,b))
                d=vector(q[a],q[b])
                stats[rel].append(d)
                if (i,a,b) not in pairs:
                    base[a+'|'+b].append(d);pairs.add((i,a,b))
    # Declared inverse vocabulary. Swap subject and object before pooling.
    # This does not supply a preferred axis, sign, distance or size.
    inverse={}
    for x,y in [('left of','right of'),('above','below'),('over','under'),('behind','in front of')]:
        for a,b in [(x,y),(y,x)]:
            joined=stats[a]+[tuple(-t for t in r) for r in stats[b]]
            if len(joined)>=5:
                inverse[a]=dict(**summarize(joined),direct=len(stats[a]),other=b)
    data=dict(inverse=inverse,relations={k:summarize(v) for k,v in stats.items() if len(v)>=5},
              pairs={k:summarize(v) for k,v in base.items() if len(v)>=10},
              phrases=PHRASES,aliases=ALIASES,observations=len(observed),images=len({r[0] for r in observed}))
    for k,v in sorted(data['relations'].items()):print(k,v['n'],v['median'],v['positive'])
    Path('layout.json').write_text(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n')
    print(len(data['pairs']),len(observed),data['images'],'DONE')
if __name__=='__main__':main()
