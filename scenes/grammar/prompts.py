"""Direction reversals with paired seeds plus a uniform validation caption sample."""
import json,random,re,zipfile
from pathlib import Path

PAIRS=[
 ('cat','backpack','on the floor near a window'),
 ('vase','bottle','in a watercolor still life'),
 ('dog','suitcase','on a train platform at night'),
 ('bus','motorcycle','on a rainy road'),
 ('bench','potted plant','in a sunny plaza'),
 ('zebra','giraffe','in a savanna at sunrise'),
 ('bicycle','fire hydrant','in a snowy street'),
 ('sandwich','cup','on a wooden counter'),
 ('airplane','boat','in a painted travel poster'),
 ('clock','couch','in a minimalist living room'),
 ('kite','horse','in a windy field'),
 ('bird','cow','in a picture book illustration'),
 ('apple','bowl','in a bright kitchen'),
 ('umbrella','chair','on a beach at sunset'),
 ('book','laptop','in a studio photograph'),
 ('tennis racket','sports ball','on a clay court')
]
def main():
    rng=random.Random(7116251)
    def seeds():return [rng.randrange(2**31) for _ in range(2)]
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    def noun(x):return ('an ' if x[0] in 'aeiou' else 'a ')+x
    previous=set();images=set()
    for folder in ('glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
        for p in json.loads(Path('../'+folder+'/prompts.json').read_text()):
            if 'image' in p:images.add(p['image'])
            if 'text' in p:previous.add(norm(p['text']))
    rows=[]
    for i,(a,b,tail) in enumerate(PAIRS):
        seed=seeds()
        for d in (['left','right'] if i<8 else ['above','below']):
            term='to the '+d+' of' if i<8 else d
            text=(noun(a)+' '+term+' '+noun(b)+' '+tail+', in soft light.').capitalize()
            rows.append(dict(group='direction',pair=i,text=text,seeds=seed,expected=[a,b],relation=d))
    with zipfile.ZipFile('anno.zip') as z:
        def read(k):return json.loads(z.read('annotations/captions_'+k+'2017.json'))['annotations']
        train={norm(r['caption']) for r in read('train')}
        pool=sorted(read('val'),key=lambda r:r['id'])
        rng.shuffle(pool)
        used=set(images)
        for r in pool:
            if norm(r['caption']) in previous or r['image_id'] in used or norm(r['caption']) in train:continue
            used.add(r['image_id'])
            rows.append(dict(group='natural',image=r['image_id'],caption_id=r['id'],text=r['caption'].strip(),seeds=seeds()))
            if len(rows)==64:break
    assert all(norm(p['text']) not in train|previous for p in rows)
    assert len({norm(p['text']) for p in rows})==64
    for j,p in enumerate(rows):p['index']=j
    Path('prompts.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
