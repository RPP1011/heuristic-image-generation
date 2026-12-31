"""Select new captions using text and annotations only, before rendering."""
import zipfile,random,re,json
from pathlib import Path
def read(k):return json.loads(Path(k+'.json').read_text())
def draw():
    rng=random.Random(5007361)
    seen=set(read('exclude')['image'])|{p.get('image') for p in read('holdout')}
    used=set(read('exclude')['text'])|{p['text'].lower() for p in read('holdout')}
    with zipfile.ZipFile('anno.zip') as z:
        used.update(a['caption'].strip().lower() for a in json.load(z.open('annotations/captions_train2017.json'))['annotations'])
        captions=json.load(z.open('annotations/captions_val2017.json'))['annotations']
        labels=json.load(z.open('annotations/instances_val2017.json'))
    obj={}
    for a in labels['annotations']:
        if not a['iscrowd']:obj.setdefault(a['image_id'],set()).add(a['category_id'])
    names={r['id']:r['name'] for r in labels['categories']}
    aliases={'dining table':['table'],'couch':['sofa'],'sports ball':['ball'],'tennis racket':['racket','racquet'],
             'bicycle':['bike'],'motorcycle':['motorbike'],'cell phone':['phone'],'tv':['television'],'airplane':['plane']}
    people=re.compile(r'\b(person|people|men|man|woman|women|player|players|skier|surfer|skateboarder|snowboarder|cyclist|runner|batter|rider|lady|gentleman|adult|guy)\b',re.I)
    rows=[]
    rng.shuffle(captions)
    for group,n in [('prop',64),('other',32)]:
        count=0
        for a in captions:
            t=a['caption'].strip()
            i=a['image_id']
            if not 0<len(t)<=350 or t.lower() in used or i in seen or 1 not in obj.get(i,set()) or not people.search(t):continue
            wanted=[]
            for k in sorted(obj[i]-{1}):
                name=names[k]
                if any(re.search(r'\b'+s+r'(?:s|es)?\b',t,re.I) for s in [name]+aliases.get(name,[])):wanted.append(name)
            if bool(wanted)!=(group=='prop'):continue
            seen.add(i)
            used.add(t.lower())
            rows.append(dict(index=len(rows),text=t,image=i,caption=a['id'],group=group,props=wanted,
                             seeds=[rng.randrange(2**31) for _ in range(2)]))
            count+=1
            if count==n:break
        assert count==n
    return rows
if __name__=='__main__':
    value=json.dumps(draw(),indent=1)+'\n'
    path=Path('focus.json')
    if path.exists():assert path.read_text()==value
    path.write_text(value)
