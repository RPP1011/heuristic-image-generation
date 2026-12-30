"""Paired prompts fixed before rendering, with separate labels for external evaluation."""
import json, random, re
from zipfile import ZipFile
from pathlib import Path

PAIRS=[
('side','bottle','vase','left','right','A brown bottle sits to the left of a green vase.','A brown bottle sits to the right of a green vase.'),
('side','cat','dog','right','left','A black cat to the right of a white dog on a lawn.','A black cat to the left of a white dog on a lawn.'),
('side','bird','bench','above','below','A small bird above a park bench.','A small bird below a park bench.'),
('side','fork','spoon','below','above','A silver fork underneath a wooden spoon.','A silver fork above a wooden spoon.'),
('side','bicycle','truck','left','right','A yellow bicycle parked to the left of a blue truck.','A yellow bicycle parked to the right of a blue truck.'),
('side','airplane','boat','above','below','A passenger airplane higher than a white boat in a surreal painting.','A passenger airplane lower than a white boat in a surreal painting.'),
('contact','apple','bowl','inside','beside','A red apple inside a ceramic bowl.','A red apple beside a ceramic bowl.'),
('contact','cat','suitcase','beside','inside','A cat curled up next to a suitcase.','A cat curled up inside a suitcase.'),
('contact','cup','book','on','beside','A coffee cup resting on top of a closed book.','A coffee cup next to a closed book.'),
('contact','dog','couch','beside','on','A dog sitting next to a brown couch.','A dog sitting on a brown couch.'),
('contact','bird','chair','on','beside','A blue bird perched on a chair.','A blue bird beside a chair.'),
('contact','teddy bear','backpack','inside','beside','A teddy bear inside a red backpack.','A teddy bear alongside a red backpack.'),
('action','person','horse','ride','beside','A woman riding a horse across a meadow.','A woman standing next to a horse in a meadow.'),
('action','person','bicycle','beside','ride','A child standing next to a bicycle in the street.','A child riding a bicycle in the street.'),
('action','person','umbrella','hold','beside','A man holding a purple umbrella in the rain.','A man next to a purple umbrella in the rain.'),
('action','person','handbag','beside','hold','A woman beside a black handbag on a platform.','A woman carrying a black handbag on a platform.'),
('roles','dog','cat','chase','reverse','A dog chasing a cat through fallen leaves.','A cat chasing a dog through fallen leaves.'),
('roles','horse','person','pull','reverse','A horse pulling a man along a path.','A man pulling a horse along a path.'),
('roles','person','dog','hold','passive','A man holding a dog in his arms.','A dog being held by a man.'),
('roles','person','motorcycle','ride','passive','A rider on a motorcycle.','A motorcycle ridden by a rider.')]
OPEN=[
 'At sunrise a sailboat passes under a stone arch in calm water.',
 'A yellow banana on a plate to the left of a glass of water.',
 'A brass key hangs inside a transparent cube on a marble pedestal.',
 'A giraffe looking over a fence while a zebra drinks from a pool.',
 'An orange tabby sleeps underneath a bench next to a fountain.',
 'A stack of old maps under a compass, lit by a single candle.',
 'A violinist on a rooftop plays to a flock of paper cranes at dusk.',
 'A bicycle leans against a tree behind a blue bus on a hillside.'
]


def main():
    rows=[]
    for n,(group,a,b,r,s,p,q) in enumerate(PAIRS):
        for side,text in enumerate([p,q]):
            rel=[r,s][side]
            sub,obj=a,b
            if rel=='reverse':
                sub,obj=b,a
                rel=r
            if rel=='passive':
                rel=r
            rows.append(dict(group=group,pair=n,index=len(rows),text=text,
                             expected=[sub,rel,obj],seeds=[618237+n*2,618238+n*2]))
    for text in OPEN:
        n=len(rows)
        rows.append(dict(group='open',index=n,text=text,seeds=[618237+n*2,618238+n*2]))
    with ZipFile('anno.zip') as f:
        val=json.load(f.open('annotations/captions_val2017.json'))['annotations']
        norm=lambda s:' '.join(re.findall('[a-z0-9]+',s.lower()))
        seen={norm(c['caption']) for c in json.load(f.open('annotations/captions_train2017.json'))['annotations']}
    for study in ('context','surface_parts'):
        old=Path('..')/study/'prompts.json'
        if not old.exists():old=Path(study)/'prompts.json'
        seen.update(norm(p['text']) for p in json.loads(old.read_text()))
    assert not any(norm(p['text']) in seen for p in rows)
    random.Random(991286).shuffle(val)
    images=set()
    for c in val:
        if c['image_id'] in images or norm(c['caption']) in seen:continue
        images.add(c['image_id'])
        n=len(rows)
        rows.append(dict(group='val',index=n,text=c['caption'].strip(),id=c['id'],seeds=[618237+n*2,618238+n*2]))
        if len(images)==16:break
    Path('prompts.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    main()
