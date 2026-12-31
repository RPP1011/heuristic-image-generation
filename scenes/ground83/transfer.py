"""How often does the new rule help the catalog match actual annotated instance counts?"""
from collections import Counter,defaultdict
from pathlib import Path
import sys,json,zipfile
from plan import read,save
from ground import Ground,canonical
from context import additions,terms,corpus
from report import interval
import numpy as np
def run(worker):
    with zipfile.ZipFile('anno.zip') as z:
        cap=json.load(z.open('annotations/captions_val2017.json'))['annotations']
        ann=json.load(z.open('annotations/instances_val2017.json'))
    area={r['id']:r['width']*r['height'] for r in ann['images']}
    labels={q['id']:q['name'] for q in ann['categories']}
    counts=defaultdict(Counter)
    for q in ann['annotations']:
        if not q['iscrowd'] and q['area']>.003*area[q['image_id']]:
            counts[q['image_id']][labels[q['category_id']]]+=1
    e=Ground();records=[]
    for i,v in enumerate(sorted(cap,key=lambda r:r['id'])):
        if i%4!=worker:continue
        text=v['caption']
        query,_=e.rewrite(text)
        matches,_=terms(e.lib.planner,query)
        named=[q for q in matches if q['word']]
        if not named:continue
        names=[q['name'] for q in named]
        e.note={}
        before=additions(corpus().infer(text),names,e.lib.db,text)
        if not before:continue
        after=e.filter_additions(text,names,before)
        if before==after:continue
        c=Counter()
        for q in named:c[canonical(q['name'])]+=q['count']
        for k in before:
            if k in after:continue
            actual=counts[v['image_id']][k]
            records.append([v['image_id'],v['id'],k,'link' if k in e.note['blocked'] else 'other',actual,c[k]+1,c[k]])
    save('transfer_'+str(worker),dict(n=(len(cap)+3-worker)//4,rows=records))
    print(worker,len(records))
def report():
    a=read('transfer_rows')
    out=dict(n=a['n'])
    for k in ('link','other','all'):
        rows=[r for r in a['rows'] if k=='all' or k==r[3]]
        ids={r[0]:i for i,r in enumerate(rows)}
        old=np.array([int(x==y) for *_,x,y,z in rows])
        new=np.array([int(x==z) for *_,x,y,z in rows])
        out[k]=dict(n=len(rows),images=len(ids),captions=len(set(r[1] for r in rows)),
            before=int(old.sum()),after=int(new.sum()),delta=interval(new-old,[ids[r[0]] for r in rows]),
            top=Counter(r[2] for r in rows).most_common(6))
    print(out);save('transfer',out)
if __name__=='__main__':
    if sys.argv[1]=='collect':
        tasks=[read('transfer_'+str(j)) for j in range(4)]
        save('transfer_rows',dict(n=sum(v['n'] for v in tasks),rows=sum([v['rows'] for v in tasks],[])))
        report()
    elif sys.argv[1]=='report':report()
    else:run(int(sys.argv[1]))
