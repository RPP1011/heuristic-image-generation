"""Freeze fresh validation captions without consulting the output of either model."""
import json,re,random,zipfile,hashlib
from pathlib import Path
from collections import defaultdict
import gzip
BASE=[
 ('apple on a ceramic plate','red','green'),
 ('bicycle leaning against a garden wall','blue','red'),
 ('car stopped at an intersection','black','white'),
 ('dog asleep in the grass','brown','white'),
 ('backpack on a wooden chair','red','blue'),
 ('vase standing by a window','yellow','green'),
 ('umbrella above a crowded sidewalk','black','red'),
 ('bus driving through a city','yellow','blue'),
 ('horse beside a wooden fence','white','brown'),
 ('boat on a lake at sunset','blue','white'),
 ('cat looking out of a window','black','orange'),
 ('cup sitting on a breakfast table','red','yellow'),
 ('truck parked near a warehouse','green','black'),
 ('bench in a small park','blue','green'),
 ('suitcase next to a bed','red','black'),
 ('airplane taking off from a runway','white','blue')]
OPEN=[
 'A porcelain fox with gold ears and a long curled tail on a mantelpiece.',
 'A glass submarine passing through a kelp forest at midnight.',
 'Two silver rings and one ruby ring resting on black velvet.',
 'A rainy boulevard reflected in the brass bell of a trumpet.',
 'A translucent jellyfish floating beneath an orange moon.',
 'A tiny blue dragon curled up inside a teacup, in colored pencil.',
 'An embroidered owl on the pocket of a red denim jacket.',
 'A faded sign reading OPEN LATE in the window of a corner store.']
def choose():
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    rng=random.Random(735221)
    previous=set();images=set()
    for folder in ('surroundings','world','frames','actors','binding','regions','furniture','support/confirm','support','support/observed','camera','scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
        for p in json.loads(Path('../'+folder+'/prompts.json').read_text()):
            if 'image' in p:images.add(p['image'])
            if 'text' in p:previous.add(norm(p['text']))
    for r in json.loads(gzip.decompress(Path('../frames/inventory.json.gz').read_bytes())):
        images.add(r['image']);previous.add(norm(r['text']))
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
    rows=[]
    for j,(base,*times) in enumerate(BASE):
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for time in times:
            sentence='A close view of '+('an ' if time[0] in 'aeiou' else 'a ')+time+' '+base+'.'
            assert norm(sentence) not in previous,sentence
            rows.append(dict(index=len(rows),group='paired',pair=j,subject=base,text=sentence,seeds=seeds))
    for group,size in [('random',40),('color',16)]:
        start=len(rows)
        for r in captions:
            i=r['image_id']
            text=norm(r['caption'])
            if i in images or text in previous:continue
            if group=='color' and not re.search(r'\b(red|orange|yellow|green|blue|purple|black|white|brown|pink|gray|grey)\b',text):continue
            rows.append(dict(index=len(rows),group=group,image=i,caption_id=r['id'],text=r['caption'].strip(),
                  seeds=[rng.randrange(2**31) for _ in range(2)]))
            previous.add(text)
            images.add(i)
            if len(rows)==start+size:break
        assert len(rows)==start+size,(group,len(rows)-start)
    for sentence in OPEN:
        assert norm(sentence) not in previous,sentence
        rows.append(dict(index=len(rows),group='open',text=sentence,seeds=[rng.randrange(2**31) for _ in range(2)]))
    assert len(rows)==96
    return rows
if __name__=='__main__':
    data=json.dumps(choose(),indent=2)+'\n'
    path=Path('prompts.json')
    if path.exists():assert path.read_text()==data
    path.write_text(data)
    print(hashlib.sha256(data.encode()).hexdigest())
