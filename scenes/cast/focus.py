"""Draw captions with one designated, annotated member of the fitted foreground vocabulary."""
from pathlib import Path
import zipfile,json,random,re
def read(f):return json.loads(Path(f+'.json').read_text())
def draw():
    rng=random.Random(6631085)
    old=read('exclude')
    seen=set(old['image'])|{p.get('image') for p in read('holdout')}
    text=set(old['text'])|{p['text'].lower() for p in read('holdout')}
    with zipfile.ZipFile('anno.zip') as z:
        val=json.load(z.open('annotations/instances_val2017.json'))
        text.update(p['caption'].strip().lower() for p in json.load(z.open('annotations/captions_train2017.json'))['annotations'])
        captions=json.load(z.open('annotations/captions_val2017.json'))['annotations']
    cats=set(read('../fusion/sources'))
    names={x['id']:x['name'] for x in val['categories']}
    labels={}
    for a in val['annotations']:
        if not a['iscrowd']:labels.setdefault(a['image_id'],set()).add(names[a['category_id']])
    candidates={k:[] for k in sorted(cats)}
    for r in captions:
        i=r['image_id']
        s=r['caption'].strip()
        if not 0<len(s)<=350 or i in seen or s.lower() in text:continue
        for k in sorted(labels.get(i,set())&cats):
            if re.search(r'\b'+k+r'\b',s.lower()):candidates[k].append((s,i,r['id']))
    for group in candidates.values():rng.shuffle(group)
    rows=[]
    # Randomized round robin favors coverage over the natural frequency of common nouns.
    for _ in range(5):
        keys=list(candidates)
        rng.shuffle(keys)
        for k in keys:
            while candidates[k]:
                s,i,c=candidates[k].pop()
                if i in seen or s.lower() in text:continue
                rows.append(dict(index=len(rows),text=s,image=i,caption=c,target=k,
                                 seeds=[rng.randrange(2**31) for j in range(2)]))
                text.add(s.lower())
                seen.add(i)
                break
            if len(rows)==96:return rows
    raise ValueError('insufficient captions')
if __name__=='__main__':
    rows=draw()
    Path('focus.json').write_text(json.dumps(rows,indent=1)+'\n')
    print(len(rows),len({r['target'] for r in rows}))
