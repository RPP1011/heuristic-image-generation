"""Freeze a fresh, paired attribute and natural seating test before rendering."""
import json,re,random,zipfile,hashlib
from pathlib import Path
from collections import defaultdict
# Each swap uses the same layout seeds and changes only two color words.
SWAPS=[
 'A {a} bottle with a {b} label on a kitchen counter.',
 'A laptop with a {a} keyboard and a {b} screen on a desk.',
 'A parked {a} car with {b} wheels on a quiet street.',
 'An empty {a} bench with a {b} back in a small park.',
 'A {a} bicycle with a {b} saddle leaning near a wall.',
 'A {a} handbag with {b} handles in a shop window.',
 'A {a} cup with a {b} handle in front of a window.',
 'A dog with {a} ears and a {b} nose looking at the camera.',
 'A chair with a {a} seat and a {b} back in a bedroom.',
 'A {a} bottle with a {b} cap next to an apple.',
 'A {a} car with a {b} roof by a fence.',
 'A {a} eyed dog with {b} ears in a grassy field.',
 'A {a} bus stopped beside a {b} car.',
 'A {a} umbrella above a {b} chair on the beach.',
 'A {a} suitcase next to a {b} backpack on the floor.',
 'A {a} bowl beside a {b} cup in a cafe.']
OPEN=[
 'In the mist, a narrow footbridge crosses a deep gorge between pine forests.',
 'A pair of hikers in bright jackets silhouetted on a snow ridge at sunrise.',
 'Porcelain tea set on a wooden tray painted with cranes and reeds.',
 'A small cardboard castle with four turrets on a patterned carpet.',
 'A street vendor handing a paper bag to a woman wearing glasses.',
 'A red fox curled up in a ring of yellow leaves.',
 'A brown horse reflected in a lake with snowcapped mountains behind it.',
 'A bus shelter advertising a concert with the words LIVE TONIGHT.',
 'A little boy in green shorts holding a yellow kite above his head.',
 'A sliced lemon beside a cracked egg and a pile of flour.',
 'A paper cutout of three hot air balloons high over a town.',
 'A watercolor painting of a sailboat passing a lighthouse at dusk.',
 'A neon purple dragon coiling around a glass skyscraper at night.',
 'A dog peeking out from under a wooden chair.',
 'An astronaut repairing a silver bicycle on the moon.',
 'A glass sphere filled with a tiny forest on a black cloth.']
def choose():
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    rng=random.Random(735204)
    previous=set();images=set()
    for folder in ('regions','furniture','support/confirm','support','support/observed','camera','scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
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
    rows=[]
    for j,t in enumerate(SWAPS):
        seeds=[rng.randrange(2**31) for _ in range(2)]
        a,b=[('red','blue'),('green','yellow'),('purple','orange'),('blue','pink')][j%4]
        for i in range(2):
            s=t.format(a=a,b=b)
            assert norm(s) not in previous
            rows.append(dict(index=len(rows),group='swap',pair=j,text=s,seeds=seeds))
            a,b=b,a
    for group,count in [('seat',32),('random',16)]:
        start=len(rows)
        for r in captions:
            i=r['image_id']
            text=norm(r['caption'])
            if i in images or text in previous:continue
            attrs={}
            if group=='seat':
                label=next((k for k in ['chair','bench','couch'] if k in accepted[i] and re.search({'chair':r'\bchairs?\b','bench':r'\bbench(es)?\b','couch':r'\b(couch(es)?|sofas?)\b'}[k],text)),None)
                if not label or not re.search(r'\b(sit|sat|sits|sitting|seated|lying|laying|sleeping|resting)\b',text):continue
                person=r'\b(people|child|children|man|men|woman|women|persons?|boys?|girls?|lad(y|ies)|guy|baby|kids?|couple)\b'
                target=next((k for k,pattern in [('person',person),('cat',r'\b(cats?|kittens?)\b'),('dog',r'\b(dogs?|puppy|puppies)\b')] if k in accepted[i] and re.search(pattern,text)),None)
                if not target:continue
                attrs=dict(subject=target,surface=label)
            rows.append(dict(index=len(rows),group=group,image=i,caption_id=r['id'],text=r['caption'].strip(),
                          seeds=[rng.randrange(2**31) for _ in range(2)],**attrs))
            previous.add(text)
            images.add(i)
            if len(rows)==start+count:break
        assert len(rows)==start+count,len(rows)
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
