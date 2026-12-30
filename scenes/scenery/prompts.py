"""Setting contrasts with paired seeds plus a uniform validation caption sample."""
import json,random,re,zipfile
from pathlib import Path

PAIRS=[
 ('A red bicycle','on a winding road in the mountains','beside a sandy beach'),
 ('A black dog','in a grassy park surrounded by trees','in fresh snow beneath a blue sky'),
 ('A wooden bench','on a sidewalk in a busy city','on grass beside a lake'),
 ('A white horse','in a green meadow','on the sand next to the sea'),
 ('Two hikers','on a snowy mountain','in a rocky desert'),
 ('A yellow bus','on a city street lined with buildings','on a dirt road through a forest'),
 ('A blue car','on a paved road in the city','on a frozen lake surrounded by snow'),
 ('A skateboarder','on concrete steps in a town square','in a living room with a wooden floor'),
 ('A ceramic bowl','on a kitchen counter','on a blanket in a grassy field'),
 ('A brown suitcase','on the pavement at a station','on a bedroom floor by a window'),
 ('A laptop','on a desk in an office','on a blanket at the beach'),
 ('A pair of chairs','on a wooden floor in a room','on sand facing the ocean'),
 ('A small boat','on calm water beneath a clear sky','on a rocky shore beneath a cliff'),
 ('A child flying a kite','in a green field','on a sandy beach at sunset'),
 ('A bicycle and a backpack','in a room with a brick wall','in a snowy forest'),
 ('A cat','on a soft blanket in a bedroom','on a paved path beside a fence')
]
OPEN={
 'landscape':['Sunset reflecting in a flooded rice terrace beneath a volcano.',
  'A sweeping view of a moonlit canyon, with a thin river at the bottom.',
  'An aerial photograph of a salt marsh in autumn.',
  'Sunlight streaming through a misty bamboo grove.'],
 'material':['A translucent green teapot on polished marble.',
  'A close-up of a silver ring on navy velvet.',
  'A wooden toy train with shiny brass wheels.',
  'A slice of lemon suspended inside an ice cube.'],
 'style':['A lighthouse at night rendered as a linocut print.',
  'Loose watercolor of a child looking out a train window.',
  'An embroidered map of a garden filled with red flowers.',
  'A paper collage of a city skyline in the rain.'],
 'unusual':['An enormous pear floating above a tiny sailboat.',
  'A turtle carrying a library on its back.',
  'A blue fox playing a violin beneath the northern lights.',
  'An astronaut watering sunflowers in a greenhouse on Mars.'],
 'action':['A chef in an apron rolling out dough with both hands.',
  'A woman giving a yellow umbrella to a man in a raincoat.',
  'Two tennis players shaking hands across a net.',
  'A musician holding a trumpet to her lips on a dimly lit stage.'],
 'geometry':['Three glass spheres in a triangle, one red and two blue.',
  'A yellow cube inside a wire cage on a white background.',
  'A green ladder leaning against a circular tower.',
  'Four white plates in a straight line on a blue tablecloth.'],
 'text':['A chalkboard that reads "FRESH BREAD" in a small bakery.',
  'An orange street sign marked "ELM WAY" above a traffic signal.',
  'A travel poster with the word "ALASKA" across the top.',
  'A birthday cake with pink icing spelling "MAYA".'],
 'relations':['A white cat inside a cardboard box under a chair.',
  'A green mug to the right of a blue book, with a pencil on the book.',
  'A golden retriever looking into a mirror beside a red sofa.',
  'A red balloon behind a wooden fence and a blue balloon in front.']
}
def main():
    rng=random.Random(42998371)
    def seeds():return [rng.randrange(2**31) for _ in range(2)]
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    previous=set();images=set()
    for folder in ('structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
        for p in json.loads(Path('../'+folder+'/prompts.json').read_text()):
            if 'image' in p:images.add(p['image'])
            if 'text' in p:previous.add(norm(p['text']))
    rows=[]
    for i,(subject,a,b) in enumerate(PAIRS):
        seed=seeds()
        for setting in (a,b):
            rows.append(dict(group='setting',pair=i,text=subject+' '+setting+'.',seeds=seed,
                subject=subject,setting=setting))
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
