"""Freeze fresh validation captions without consulting the output of either model."""
import json,re,random,zipfile,hashlib
from pathlib import Path
from collections import defaultdict
import gzip
BASE=[
 ('A single red apple','on a wooden countertop','on the grass'),
 ('A blue bicycle','against a brick wall','beside a wire fence'),
 ('A pair of black shoes','on a tiled floor','on a sandy beach'),
 ('A brown horse','on a dirt path','in fresh snow'),
 ('A large dog resting','on a wool blanket','on a green lawn'),
 ('A skateboard','on a concrete sidewalk','on a hardwood floor'),
 ('A white bowl of fruit','on a checkered tablecloth','on a wooden table'),
 ('A canvas backpack','on a bed','on a gravel road'),
 ('A folded umbrella','on the kitchen floor','on a beach'),
 ('A small white car','on a snow covered road','parked on grass'),
 ('A stuffed teddy bear','against a wood paneled wall','against a brick wall'),
 ('A cell phone lying','on a wooden desk','on a colorful blanket'),
 ('A cat curled up','on a tiled floor','on a striped quilt'),
 ('A park bench','in a field of green grass','on a stone pavement'),
 ('A vase of flowers','in front of a window','against a bare brick wall'),
 ('A tennis ball','on a sandy path','on a wooden floor')]
OPEN=[
 'A cobalt teapot pouring tea into a porcelain cup on a granite countertop.',
 'A street mural of a heron on the side of a brick warehouse.',
 'A stack of pancakes with blueberries on a plate beside a folded napkin.',
 'A tiny red lighthouse perched above a rocky coastline in a storm.',
 'A brass pocket watch nestled in crumpled green velvet.',
 'Sunlight shining through the stained glass of an empty cathedral.',
 'Watercolor of a lighthouse reflected in a puddle under a purple sky.',
 'A sign reading FRESH BREAD on a chalkboard behind a bakery counter.']
def choose():
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    rng=random.Random(470321)
    previous=set();images=set()
    for folder in ('world','frames','actors','binding','regions','furniture','support/confirm','support','support/observed','camera','scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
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
            sentence=base+' '+time+'.'
            assert norm(sentence) not in previous
            rows.append(dict(index=len(rows),group='paired',pair=j,subject=base,text=sentence,seeds=seeds))
    for group,size in [('random',40),('surface',16)]:
        start=len(rows)
        for r in captions:
            i=r['image_id']
            text=norm(r['caption'])
            if i in images or text in previous:continue
            if group=='surface' and not re.search(r'\b(brick|wooden|wall|floor|grass|carpet|sidewalk|pavement|counter|tile|tiled|blanket|tablecloth|sand|gravel|road|snow|dirt|rug)\b',text):continue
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
