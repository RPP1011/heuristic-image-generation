"""Direction reversals with paired seeds plus a uniform validation caption sample."""
import json,random,re,zipfile
from pathlib import Path

PAIRS=[
 ('bicycle','car','on a cobbled city street'),
 ('dog','bench','in a park in autumn'),
 ('bottle','cup','on a kitchen table'),
 ('chair','clock','in a sunlit room'),
 ('book','laptop','in a university library'),
 ('handbag','cell phone','in a fashion photograph'),
 ('vase','bowl','in a painted still life'),
 ('scissors','spoon','on a white counter')
]
def main():
    rng=random.Random(51990628)
    def seeds():return [rng.randrange(2**31) for _ in range(2)]
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    def noun(x):return ('an ' if x[0] in 'aeiou' else 'a ')+x
    previous=set();images=set()
    for folder in ('grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
        for p in json.loads(Path('../'+folder+'/prompts.json').read_text()):
            if 'image' in p:images.add(p['image'])
            if 'text' in p:previous.add(norm(p['text']))
    rows=[]
    for i,(a,b,tail) in enumerate(PAIRS):
        seed=seeds()
        for d in ['left','right','above','below']:
            term='to the '+d+' of' if d in ('left','right') else d
            text=(noun(a)+' '+term+' '+noun(b)+' '+tail+', with soft shadows.').capitalize()
            rows.append(dict(group='direction',pair=i,text=text,seeds=seed,expected=[a,b],relation=d))
    for row in rows:
        d=row['relation']
        phrase=('to the '+d+' of') if d in ('left','right') else d
        assert ' '+phrase+' ' in row['text']
        assert 'to the above' not in row['text'] and 'to the below' not in row['text']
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
