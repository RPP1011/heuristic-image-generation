"""Fresh support pairs, sampled validation captions and broader written prompts."""
import json,random,re,zipfile
from pathlib import Path
PAIRS=[
 ('cat','a wooden chair'),('dog','a park bench'),('backpack','a dining chair'),
 ('suitcase','a bed'),('book','a wooden bench'),('laptop','a dining table'),
 ('vase','a dining table'),('teddy bear','a couch'),('apple','a dining table'),
 ('cup','a dining table'),('cat','a bed'),('bottle','a park bench'),
 ('bird','a wooden bench'),('dog','a couch'),('remote','a bed'),('handbag','a chair')]
OPEN={
 'fabric':['A gray cat lying on a wool blanket by a window.',
 'A small brown dog curled up on a pillow.',
 'A red book resting on a folded blanket.',
 'A yellow backpack on a patterned rug.'],
 'materials':['A polished stone egg on a square of black silk.',
 'A clay teapot with a bamboo handle and a porcelain lid.',
 'A transparent glass bear on a mirror.',
 'An enamel pin shaped like a mountain with a copper rim.'],
 'landscapes':['A sunlit waterfall splitting around a boulder between two cliffs.',
 'The view from the bow of a ship approaching an iceberg.',
 'Red poppies lining a curving track through the hills.',
 'A giant cave lit by one shaft of sunlight.'],
 'action':['An artist reaching up to paint a mural on a blue wall.',
 'Two hikers sharing binoculars on a mountaintop.',
 'A baseball player sliding into home plate.',
 'A woman sitting on a sofa crossing her ankles.'],
 'style':['A subway platform in a two-color risograph print.',
 'An ink wash painting of a tiny boat in a sea of fog.',
 'A pastel portrait of a white horse with a ribbon.',
 'A paper cutout of a forest with an orange fox.'],
 'geometry':['A pyramid made from six red balls against a gray wall.',
 'A transparent cube containing a smaller yellow cube.',
 'Three copper rings linked in a row.',
 'A stack of four plates with alternating blue and green edges.'],
 'text':['A yellow street sign marked "SLOW" near a school.',
 'The word "LEAF" made from branches on a white floor.',
 'A large wooden crate labeled "GLASS".',
 'A postcard from a small town titled "WEST WIND".'],
 'unusual':['A polar bear reading a book on a red couch.',
 'A house balanced on the back of a giant turtle.',
 'A floating island reflected in a puddle on a street.',
 'A tiny giraffe standing on a table beside a cup.']
}
def main():
    rng=random.Random(2384719)
    def seeds():return [rng.randrange(2**31) for _ in range(2)]
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    previous=set();images=set()
    for folder in ('camera','scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
        for p in json.loads(Path('../'+folder+'/prompts.json').read_text()):
            if 'image' in p:images.add(p['image'])
            if 'text' in p:previous.add(norm(p['text']))
    rows=[]
    for i,(label,base) in enumerate(PAIRS):
        seed=seeds()
        target='dining table' if 'table' in base else base.split()[-1]
        for rel in ('on','beside'):
            text=('An ' if label[0] in 'aeiou' else 'A ')+label+' '+rel+' '+base+' in soft afternoon light.'
            rows.append(dict(group='support',pair=i,relation=rel,text=text,seeds=seed,label=label,target=target))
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
    for group,items in OPEN.items():
        for t in items:rows.append(dict(group=group,text=t,seeds=seeds()))
    assert len(rows)==96
    assert all(norm(p['text']) not in train|previous for p in rows)
    assert len({norm(p['text']) for p in rows})==96
    for j,p in enumerate(rows):p['index']=j
    Path('prompts.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
