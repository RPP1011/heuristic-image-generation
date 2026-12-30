"""Direction reversals with paired seeds plus a uniform validation caption sample."""
import json,random,re,zipfile
from pathlib import Path

PAIRS=[
 ('dog','horse','in an open pasture'),('bicycle','car','on a paved street'),
 ('zebra','elephant','at the edge of a forest'),('cup','vase','on a coffee table'),
 ('train','bus','outside a station'),('cow','sheep','on farmland'),
 ('teddy bear','suitcase','near a doorway'),('chair','bench','in a public garden'),
 ('clock','book','in a study'),('apple','carrot','in a fruit display'),
 ('airplane','boat','against a blue sky'),('bottle','pizza','on a checkered cloth'),
 ('umbrella','surfboard','in a beach scene'),('bird','cat','by a fence'),
 ('cake','banana','on a kitchen island'),('keyboard','cell phone','on an office desk')
]

def main():
    rng=random.Random(438756)
    def seeds():return [rng.randrange(2**31) for _ in range(2)]
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    def noun(x):return ('an ' if x[0] in 'aeiou' else 'a ')+x
    previous=set();images=set()
    for folder in ('grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
        for p in json.loads(Path('../'+folder+'/prompts.json').read_text()):
            if 'image' in p:images.add(p['image'])
            if 'text' in p:previous.add(norm(p['text']))
    rows=[]
    for i,(a,b,tail) in enumerate(PAIRS):
        seed=seeds()
        for d in (['left','right'] if i<8 else ['above','below']):
            term='to the '+d+' of' if i<8 else d
            text=(noun(a)+' '+term+' '+noun(b)+' '+tail+'.').capitalize()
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
