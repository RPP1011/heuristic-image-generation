"""A separate plan-only audit on 1,024 validation images, with no rendering."""
import argparse,subprocess,gzip
import numpy as np
import json,re,random,zipfile
from pathlib import Path
from collections import defaultdict
def choose():
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    rng=random.Random(2514698)
    previous=set();images=set()
    for folder in ('frames','actors','binding','regions','furniture','support/confirm','support','support/observed','camera','scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
        for p in json.loads(Path('../'+folder+'/prompts.json').read_text()):
            if 'image' in p:images.add(p['image'])
            if 'text' in p:previous.add(norm(p['text']))
    with zipfile.ZipFile('anno.zip') as z:
        def get(k):return json.loads(z.read('annotations/captions_'+k+'2017.json'))['annotations']
        ann=json.loads(z.read('annotations/instances_val2017.json'))
        names={r['id']:r['name'] for r in ann['categories']}
        accepted=defaultdict(set)
        for r in ann['annotations']:
            if not r['iscrowd']:accepted[r['image_id']].add(names[r['category_id']])
        previous.update(norm(r['caption']) for r in get('train'))
        captions=sorted(get('val'),key=lambda r:r['id'])
    rng.shuffle(captions)
    sizes={i['id']:(i['width'],i['height']) for i in ann['images']}
    boxes=defaultdict(list)
    for r in ann['annotations']:
        if r['iscrowd']:continue
        i=r['image_id']
        w,h=sizes[i]
        x,y,a,b=r['bbox']
        if a*b<.003*w*h:continue
        boxes[i].append([names[r['category_id']],*[round(q*1024,3) for q in (x/w,y/h,a/w,b/h)]])
    rows=[]
    for c in captions:
        i=c['image_id'];key=norm(c['caption'])
        if i in images or key in previous or not boxes[i]:continue
        images.add(i);previous.add(key)
        rows.append(dict(text=c['caption'].strip(),seed=rng.randrange(2**31),image=i,caption_id=c['id'],
                         truth=sorted(boxes[i],key=lambda b:-b[3]*b[4])[:7]))
        if len(rows)==1024:break
    assert len(rows)==1024
    return rows

def overlap(a,b):
    x,y,w,h=a[1:];u,v,c,d=b[1:]
    area=max(0,min(x+w,u+c)-max(x,u))*max(0,min(y+h,v+d)-max(y,v))
    return area/(w*h+c*d-area)

def result(plan,truth):
    p={x[0] for x in plan};t={x[0] for x in truth};common=p&t
    scores=[max(overlap(a,b) for a in plan for b in truth if a[0]==b[0]==k) for k in sorted(common)]
    return [2*len(common)/(len(p)+len(t)),len(common)/max(1,len(p)),len(common)/len(t),sum(scores)/len(t)]

def interval(values):
    x=np.asarray(values)
    rng=np.random.default_rng(6214)
    samples=np.concatenate([rng.choice(x,(100,len(x))).mean(1) for _ in range(100)])
    return [float(x.mean()),*np.percentile(samples,[2.5,97.5]).tolist()]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--generate',action='store_true')
    args=ap.parse_args()
    path=Path('inventory.json.gz')
    if args.generate:
        data=choose()
        # Only the inference inputs go to the planner.
        payload=json.dumps([[r['text'],r['seed']] for r in data])
        proc=subprocess.run(['node','inventory.cjs'],input=payload,text=True,capture_output=True,check=True)
        runs=json.loads(proc.stdout)
        for row,plans in zip(data,runs,strict=True):row['plans']=plans
        path.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
    data=json.loads(gzip.decompress(path.read_bytes()))
    assert len({r['image'] for r in data})==len(data)==1024
    assert not {r['image'] for r in data}&{p.get('image') for p in json.loads(Path('prompts.json').read_text())}
    out={'n':len(data)}
    fields=['set_f1','precision','recall','spatial_recall']
    results={}
    for m in ['joint','roles','layout','frames']:
        vals=np.asarray([result(r['plans'][m],r['truth']) for r in data])
        results[m]=vals
        out[m]={**dict(zip(fields,vals.mean(0).tolist())),
                'changed':sum(r['plans'][m]!=r['plans']['joint'] for r in data),
                'empty':sum(not r['plans'][m] for r in data)}
    for a,b in [('frames','joint'),('frames','roles'),('layout','joint')]:
        out[a+'_minus_'+b]={k:interval(v) for k,v in zip(fields,(results[a]-results[b]).T)}
    Path('inventory.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['joint'],out['frames'],out['frames_minus_joint'])
if __name__=='__main__':main()
