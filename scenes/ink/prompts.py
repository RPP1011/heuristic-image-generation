"""Sample held-out COCO 2017 captions without reading renderings."""
import json,zipfile,re,random,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
TARGETS={'umbrella':'umbrellas?', 'baseball bat':'(?:baseball |softball )?bats?',
         'tennis racket':'(?:tennis )?rac(?:k|qu)ets?', 'skateboard':'skateboards?',
         'bicycle':'(?:bicycles?|bikes?)', 'bench':'bench(?:es)?'}
PERSON=r'\b(?:people|person|boy|man|men|woman|women|girl|child|children|player|players|rider|skateboarder|cyclist|batter)\b'
def manifest():return json.loads((HERE/'prompts.json').read_text())
def select():
    rng=random.Random(761409)
    seen={p['image'] for d in ['external','people'] for p in json.loads((HERE/'../clay'/d/'prompts.json').read_text())}
    seen.update(p['image'] for p in json.loads((HERE/'../grip/prompts.json').read_text()))
    with zipfile.ZipFile('anno.zip') as z:
        records=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda r:r['id'])
        ann=json.load(z.open('annotations/instances_val2017.json'))
    labels={c['id']:c['name'] for c in ann['categories']}
    classes={r['id']:set() for r in ann['images']}
    for r in ann['annotations']:
        if not r['iscrowd']:classes[r['image_id']].add(labels[r['category_id']])
    rng.shuffle(records)
    rows=[]
    def take(group,n,target=None):
        start=len(rows)
        for c in records:
            i=c['image_id']
            if i in seen:continue
            text=c['caption'].strip()
            if group!='random':
                if 'person' not in classes[i] or not re.search(PERSON,text,re.I):continue
                if target and (target not in classes[i] or not re.search(r'\b'+TARGETS[target]+r'\b',text,re.I)):continue
            seen.add(i)
            rows.append(dict(index=len(rows),text=text,group=group,image=i,caption=c['id'],target=target,
                             seeds=[rng.randrange(2**31) for _ in range(2)]))
            if len(rows)-start==n:break
        print(group,target,len(rows)-start)
        assert len(rows)-start==n
    for name in TARGETS:take('interaction',8,name)
    take('people',24)
    take('random',24)
    assert len({r['text'] for r in rows})==96
    return rows
if __name__=='__main__':
    raw=json.dumps(select(),indent=2)+'\n'
    if Path('prompts.json').exists():assert Path('prompts.json').read_text()==raw
    Path('prompts.json').write_text(raw)
    print(hashlib.sha256(raw.encode()).hexdigest())
