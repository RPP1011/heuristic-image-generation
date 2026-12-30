"""Frozen foreground, controlled settings and two strata of natural captions."""
from pathlib import Path
import zipfile,json,re,random,hashlib
HERE=Path(__file__).resolve().parent
def manifest():return json.loads((HERE/'prompts.json').read_text())

def select():
    rng=random.Random(320579)
    nouns='dog cat car chair horse zebra bicycle elephant truck bear bus cow bird train giraffe backpack skateboard bench umbrella suitcase laptop cup clock airplane'.split()
    # Each setting appears twice, once in each position.
    places=['a beach','a kitchen','a mountain','a city','a forest','a bedroom','a river','a street',
        'a garden','a bathroom','a sunset','a bridge','a field','an airport','a lake','a restaurant',
        'a snowy slope','a building','a park','a harbor','an office','a road','a stadium','the ocean']
    assert len(set(nouns))==len(set(places))==24
    rng.shuffle(nouns)
    rows=[]
    for i,n in enumerate(nouns):
        seeds=[rng.randrange(2**31) for _ in range(2)]
        subject=('An ' if n[0] in 'aeiou' else 'A ')+n
        for loc in (places[i],places[(i+1)%24]):
            rows.append(dict(index=len(rows),group='swap',subject=n,place=loc,seeds=seeds,
                text=f'{subject} with {loc} in the background.'))
    previous=['clay/external','clay/people','grip','ink','syntax','fusion','inlay']
    seen={p['image'] for d in previous for p in json.loads((HERE.parent/d/'prompts.json').read_text()) if 'image' in p}
    with zipfile.ZipFile('anno.zip') as z:
        data=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda p:p['id'])
        train={p['caption'].strip().lower() for p in json.load(z.open('annotations/captions_train2017.json'))['annotations']}
    rng.shuffle(data)
    spots=set('beach sea ocean lake river mountain mountains snow forest park field grass garden sunset street city road bridge house station kitchen bedroom bathroom office restaurant store airport'.split())
    for group in ['coco','random']:
        count=0
        for r in data:
            t=r['caption'].strip();i=r['image_id']
            if i in seen or t.lower() in train:continue
            if group=='coco' and not spots.intersection(re.findall('[a-z]+',t.lower())):continue
            seen.add(i);count+=1
            rows.append(dict(index=len(rows),group=group,text=t,image=i,caption=r['id'],seeds=[rng.randrange(2**31) for _ in range(2)]))
            if count==24:break
    assert len({p['text'] for p in rows})==len(rows)==96
    return rows
if __name__=='__main__':
    raw=json.dumps(select(),indent=2)+'\n'
    if Path('prompts.json').exists():assert Path('prompts.json').read_text()==raw
    Path('prompts.json').write_text(raw)
    print(hashlib.sha256(raw.encode()).hexdigest())
