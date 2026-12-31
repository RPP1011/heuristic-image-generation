"""Additional natural validation captions mentioning an interaction and an annotated subject."""
from pathlib import Path
import random,re,zipfile,json
def read(name):return json.loads(Path(name+'.json').read_text())
def sample():
    with zipfile.ZipFile('anno.zip') as z:
        data=json.load(z.open('annotations/instances_val2017.json'))
        captions=json.load(z.open('annotations/captions_val2017.json'))['annotations']
        seen={r['caption'].strip().lower() for r in json.load(z.open('annotations/captions_train2017.json'))['annotations']}
    old=read('../motif/exclude')
    seen.update(old['text'])
    skip=set(old['image'])
    for p in read('holdout')+read('focus')+read('../motif/holdout')+read('../motif/confirm/holdout')+read('../splice55/holdout')+read('../stencil/holdout')+read('../stencil/natural'):
        seen.add(p['text'].lower())
        skip.add(p.get('image'))
    names={r['id']:r['name'] for r in data['categories']}
    labels={}
    for a in data['annotations']:
        if not a['iscrowd']:labels.setdefault(a['image_id'],set()).add(names[a['category_id']])
    fields=set(read('../tandem/model')['pairs'])
    rng=random.Random(424897)
    rng.shuffle(captions)
    rows=[]
    for c in captions:
        t=c['caption'].strip()
        i=c['image_id']
        if i in skip or t.lower() in seen or not 0<len(t)<=350:continue
        if not re.search(r'\b(man|woman|person|guy|lady|player|skater|rider|boy|girl)\b',t,re.I):continue
        if not re.search(r'\b(rides|riding|sits|sitting|seated|standing|stands|beside|holds|holding|carrying|swinging|playing|walking|using)\b',t,re.I):continue
        if re.search(r'\b(naked|nudity|nude|topless|lingerie|sexual|porn|unclothed)\b',t,re.I):continue
        tags=labels.get(i,set())
        if 'person' not in tags:continue
        wanted=[name for name in sorted(tags & fields) if re.search(r'\b'+name+r's?\b',t,re.I)]
        if not wanted:continue
        rows.append(dict(index=len(rows),text=t,props=wanted,image=i,caption=c['id'],seeds=[rng.randrange(2**31) for _ in range(2)]))
        seen.add(t.lower())
        skip.add(i)
        if len(rows)==48:break
    assert len(rows)==48
    if Path('natural.json').exists():assert rows==read('natural')
    Path('natural.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':sample()
