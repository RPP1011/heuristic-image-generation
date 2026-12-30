"""Fresh camera contrasts, COCO validation captions and authored challenge prompts."""
import json,random,re,zipfile
from pathlib import Path

PAIRS=[
 ('bicycle','a blue bicycle on a quiet road'),
 ('dog','a brown dog on the grass'),
 ('bus','a city bus on a rainy street'),
 ('horse','a horse in a sunlit field'),
 ('boat','a fishing boat on the ocean'),
 ('giraffe','a giraffe on the savanna'),
 ('airplane','a passenger airplane in a blue sky'),
 ('bench','a park bench under green trees'),
 ('cat','a sleeping cat on a tiled floor'),
 ('car','a silver car in a parking lot'),
 ('elephant','an elephant in tall grass'),
 ('train','a train at a station'),
 ('kite','a red kite in the sky'),
 ('cow','a cow in a pasture'),
 ('chair','a chair in an empty room'),
 ('motorcycle','a motorcycle on a road')
]
OPEN={
 'landscape':['A narrow green valley between two snowy ridges in the morning light.',
 'A rocky cove viewed through an arch in a cliff.',
 'A winding dirt trail disappears into fog between tall trees.',
 'An old stone aqueduct crossing the desert at sunset.'],
 'material':['A rough ceramic vase with a glossy turquoise rim.',
 'A folded velvet jacket laid on a concrete step.',
 'A plate made of carved ice on a black counter.',
 'A close photograph of a brass pocket watch with a cracked crystal.'],
 'style':['A woodcut of a blue heron among reeds.',
 'A stained glass window depicting a sailboat in a storm.',
 'A snowy train station painted with thick oil paint.',
 'A pencil sketch of a rainy city street viewed from a balcony.'],
 'unusual':['An orange elephant floating under a small green parachute.',
 'A castle inside a transparent glass apple.',
 'A giant violin standing upright on a beach.',
 'An owl wearing a raincoat while riding a bicycle.'],
 'action':['A gardener kneeling to plant a seedling.',
 'A woman catching a frisbee while running through tall grass.',
 'A surfer crouched on a board beneath a breaking wave.',
 'A man holding a phone to his left ear and waving with his right hand.'],
 'geometry':['A row of five evenly spaced orange cones.',
 'A steel ball balanced on a black cube.',
 'Four purple circles surrounding a yellow triangle.',
 'A spiral staircase seen from directly above.'],
 'text':['A cafe sign with the word "MINT" in gold lettering.',
 'A red book titled "MARSH" on a shelf.',
 'A road sign pointing right with the name "PINE HILL".',
 'A plain white mug with "HELLO" written in blue.'],
 'relations':['A black cat underneath a wooden table with a lamp on top.',
 'A parked car behind a blue bicycle beside a stone wall.',
 'Two dogs sitting on opposite sides of a fire hydrant.',
 'A banana lying to the left of a bowl of green apples.']
}
def main():
    rng=random.Random(39812657)
    def seeds():return [rng.randrange(2**31) for _ in range(2)]
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    previous=set();images=set()
    for folder in ('scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
        for p in json.loads(Path('../'+folder+'/prompts.json').read_text()):
            if 'image' in p:images.add(p['image'])
            if 'text' in p:previous.add(norm(p['text']))
    rows=[]
    for i,(label,scene) in enumerate(PAIRS):
        seed=seeds()
        opts=(f'A close up of {scene}, filling the frame.',f'A wide view of {scene}, small in the distance.') if i<8 else tuple(
            scene.capitalize()+' on the '+side+' side of the photograph.' for side in ('left','right'))
        for text in opts:
            rows.append(dict(group='scale' if i<8 else 'horizontal',pair=i,text=text,seeds=seed,label=label))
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
