"""Freeze two independent pools of natural-language prompts."""
from pathlib import Path
import hashlib,sys,json,random,os,csv,shutil
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
def manifest():return json.loads(Path('prompts.json').read_text())
SHA='fab29e41bb512a169b56acab4cf2a41dcb675e285df2efcde6640c7dd3c440eb'

def select():
    raw=Path('parti.tsv')
    if not raw.exists():
        from urllib.request import urlretrieve
        urlretrieve('https://raw.githubusercontent.com/google-research/parti/main/PartiPrompts.tsv',raw)
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==SHA
    old={r['row'] for r in json.loads((ROOT.parent/'ink/broad.json').read_text())}
    old.update(r['row'] for r in json.loads((ROOT.parent/'syntax/broad.json').read_text()))
    old.update(r['row'] for r in json.loads((ROOT.parent/'fusion/broad.json').read_text()))
    old.update(r['row'] for r in json.loads((ROOT.parent/'inlay/broad.json').read_text()))
    old.update(r['row'] for r in json.loads((ROOT.parent/'habitat/broad.json').read_text()))
    old.update(r['row'] for r in json.loads((ROOT.parent/'gather/broad.json').read_text()))
    grouped=defaultdict(list)
    for j,r in enumerate(csv.DictReader(raw.open(),delimiter='\t',quoting=csv.QUOTE_NONE)):
        if j not in old and len(r['Prompt'].strip())<=350:grouped[r['Category']].append((j,r))
    assert len(grouped)==12
    rng=random.Random(271336)
    data=[]
    for label,rows in sorted(grouped.items()):
        for j,r in rng.sample(rows,4):
            data.append(dict(index=len(data),row=j,text=r['Prompt'].strip(),group=label,
                             seeds=[rng.randrange(2**31) for _ in range(2)]))
            print(j,r['Prompt'])
    assert len({r['text'] for r in data})==48
    return data


def generate():
    import zipfile
    rows=select()
    for p in rows:p['category']=p['group'];p['group']='parti'
    prior=['clay/external','clay/people','grip','ink','syntax','fusion','inlay','habitat','gather']
    seen={p['image'] for d in prior for p in json.loads((ROOT.parent/d/'prompts.json').read_text()) if 'image' in p}
    for d in ['habitat','gather']:
        seen.update(p['image'] for p in json.loads((ROOT.parent/d/'holdout.json').read_text()))
    with zipfile.ZipFile('anno.zip') as z:
        data=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda p:p['id'])
        train={p['caption'].strip().lower() for p in json.load(z.open('annotations/captions_train2017.json'))['annotations']}
    rng=random.Random(624067)
    rng.shuffle(data)
    for r in data:
        t=r['caption'].strip();i=r['image_id']
        if i in seen or t.lower() in train:continue
        seen.add(i)
        rows.append(dict(index=len(rows),group='coco',text=t,image=i,caption=r['id'],seeds=[rng.randrange(2**31) for _ in range(2)]))
        if len(rows)==96:break
    assert len({p['text'] for p in rows})==len(rows)==96
    return rows
if __name__=='__main__':
    raw=json.dumps(generate(),indent=2)+'\n'
    if Path('prompts.json').exists():assert Path('prompts.json').read_text()==raw
    Path('prompts.json').write_text(raw)
    print(hashlib.sha256(raw.encode()).hexdigest())
