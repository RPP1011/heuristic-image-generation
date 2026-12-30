"""Freeze fresh validation captions without consulting the output of either model."""
import json,re,random,zipfile,hashlib
from pathlib import Path
from collections import defaultdict
import gzip
BASE=[
 'A bicycle leaning against a brick wall on a quiet street',
 'A sailboat floating on a lake surrounded by mountains',
 'A red car parked beside a row of tall buildings',
 'A lone horse standing in a grassy meadow',
 'A man walking his dog on a sandy beach',
 'A train pulling into an outdoor station',
 'A wooden bench overlooking a river',
 'An airplane waiting on a runway',
 'Two umbrellas in a city park',
 'An elephant crossing a dirt road',
 'A person riding a skateboard on a concrete path',
 'A passenger bus near a busy intersection',
 'A clock tower rising over the city skyline',
 'A flock of sheep on a rolling hillside',
 'A fire hydrant on a sidewalk in front of shops',
 'A motorcycle parked outside a cafe']
OPEN=[
 'A blue ceramic mug casting a long shadow across a striped tablecloth.',
 'An arched footbridge reflected in the misty canal below.',
 'A patch of golden sunlight on the floor of an empty library.',
 'A macro photograph of dew drops on a fern beside a red ladybug.',
 'A child holding a paper lantern in a garden at night.',
 'A black cat curled up in the sun on a checkered blanket.',
 'A pencil sketch of a greenhouse with broken glass panels.',
 'A neon sign spelling OPEN above a diner on a rainy night.']
def choose():
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    rng=random.Random(309117)
    previous=set();images=set()
    for folder in ('frames','actors','binding','regions','furniture','support/confirm','support','support/observed','camera','scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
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
    for j,base in enumerate(BASE):
        times=['in bright daylight','at night'] if j%2==0 else ['under an overcast sky','at sunset']
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for time in times:
            sentence=base+' '+time+'.'
            assert norm(sentence) not in previous
            rows.append(dict(index=len(rows),group='paired',pair=j,text=sentence,seeds=seeds))
    for group,size in [('random',40),('lighting',16)]:
        start=len(rows)
        for r in captions:
            i=r['image_id']
            text=norm(r['caption'])
            if i in images or text in previous:continue
            if group=='lighting' and not re.search(r'\b(night|nighttime|sunny|sunlight|sunset|sunrise|dusk|evening|overcast|foggy|cloudy|shadows|rainy|daylight|twilight)\b',text):continue
            rows.append(dict(index=len(rows),group=group,image=i,caption_id=r['id'],text=r['caption'].strip(),
                  seeds=[rng.randrange(2**31) for _ in range(2)]))
            previous.add(text)
            images.add(i)
            if len(rows)==start+size:break
        assert len(rows)==start+size,(group,len(rows)-start)
    for sentence in OPEN:
        assert norm(sentence) not in previous
        rows.append(dict(index=len(rows),group='open',text=sentence,seeds=[rng.randrange(2**31) for _ in range(2)]))
    assert len(rows)==96
    return rows
if __name__=='__main__':
    data=json.dumps(choose(),indent=2)+'\n'
    path=Path('prompts.json')
    if path.exists():assert path.read_text()==data
    path.write_text(data)
    print(hashlib.sha256(data.encode()).hexdigest())
