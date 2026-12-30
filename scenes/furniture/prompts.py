"""Sample disjoint natural captions without consulting model output."""
import json,re,random,zipfile,hashlib
from pathlib import Path
from collections import defaultdict

VOCAB={
    'dining table':'table tables',
    'chair':'chair chairs armchair armchairs',
    'bench':'bench benches',
    'couch':'sofa sofas couch couches loveseat',
    'bed':'bed beds',
}
def choose():
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    rng=random.Random(279304)
    previous=set();images=set()
    for folder in ('support/confirm','support','support/observed','camera','scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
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
    def candidates(k):
        for r in captions:
            i=r['image_id']
            text=norm(r['caption'])
            if i in images or text in previous:continue
            if k and (k not in accepted[i] or not set(text.split()).intersection(VOCAB[k].split())):continue
            yield r
    rows=[]
    for name in [*VOCAB,None]:
        stream=candidates(name)
        for _ in range(16):
            r=next(stream)
            images.add(r['image_id'])
            previous.add(norm(r['caption']))
            rows.append(dict(index=len(rows),image=r['image_id'],caption_id=r['id'],group=name or 'random',
                             text=r['caption'].strip(),seeds=[rng.randrange(2**31) for _ in range(2)]))
    assert len({r['image'] for r in rows})==96
    return rows
if __name__=='__main__':
    data=json.dumps(choose(),indent=2)+'\n'
    path=Path('prompts.json')
    if path.exists():assert path.read_text()==data
    path.write_text(data)
    print(hashlib.sha256(data.encode()).hexdigest())
