"""Counterfactual counts, collective descriptions and random COCO captions."""
from pathlib import Path
import zipfile,json,re,random,hashlib
HERE=Path(__file__).resolve().parent
def manifest():return json.loads((HERE/'prompts.json').read_text())

def select():
    rng=random.Random(401839)
    nouns='dog cat car chair horse zebra bicycle elephant truck bear bus cow bird giraffe backpack skateboard bench umbrella suitcase laptop cup apple banana donut'.split()
    rng.shuffle(nouns)
    rows=[]
    for i,n in enumerate(nouns):
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for count in ([2,4] if i%2==0 else [4,2]):
            label='Two' if count==2 else 'Four'
            rows.append(dict(index=len(rows),group='swap',subject=n,count=count,seeds=seeds,text=label+' '+n+('es.' if n in ('bench','bus') else 's.')))
    previous=['clay/external','clay/people','grip','ink','syntax','fusion','inlay','habitat']
    seen={p['image'] for d in previous for p in json.loads((HERE.parent/d/'prompts.json').read_text()) if 'image' in p}
    seen.update(p['image'] for p in json.loads((HERE.parent/'habitat/holdout.json').read_text()))
    with zipfile.ZipFile('anno.zip') as z:
        data=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda p:p['id'])
        train={p['caption'].strip().lower() for p in json.load(z.open('annotations/captions_train2017.json'))['annotations']}
    rng.shuffle(data)
    for group in ['collective','random']:
        count=0
        for r in data:
            t=r['caption'].strip();i=r['image_id']
            if i in seen or t.lower() in train:continue
            if group=='collective' and not re.search(r'\b(group|herd|flock|bunch|pair|several|few|many|row|pile|cluster|collection|couple|two|three|four|five|six)\b',t.lower()):continue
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
