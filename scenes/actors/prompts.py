"""Freeze fresh validation captions without consulting the output of either model."""
import json,re,random,zipfile,hashlib
from pathlib import Path
from collections import defaultdict
OPEN=[
 'A bicycle courier in a yellow jacket crossing a wet bridge at night.',
 'An elderly man on a wooden stool tuning an acoustic guitar.',
 'A painter on a ladder reaching up to a tall brick wall.',
 'Two women in matching purple coats waiting for a train in falling snow.',
 'A person in a red raincoat crouching beside a small gray dog.',
 'A hand pouring orange juice into a tall glass on a wooden table.',
 'A dancer in a white costume balancing on one toe against a dark blue curtain.',
 'A black and white photograph of a cyclist reflected in a shop window.',
 'A winding road between rolling lavender fields at golden hour.',
 'A vintage travel poster of a red tram with the word LISBON at the top.',
 'A glass teapot on a checkered tablecloth with a slice of lemon inside.',
 'A small lighthouse built entirely from red and white toy bricks.',
 'A watercolor of a narrow canal between tall houses in the rain.',
 'Two speckled pears inside a shallow blue bowl on a windowsill.',
 'A shadow of an airplane crossing a patchwork of green fields.',
 'A snowy owl with golden eyes perched on the roof of a blue barn.']
GROUPS={
 'seating':{
 'chair':r'chair|chairs','bench':r'bench|benches','couch':r'couch|couches|sofa|sofas'},
 'riding':{'horse':r'horse|horses','bicycle':r'bicycles?|bikes?','motorcycle':r'motorcycles?|motorbikes?','elephant':r'elephants?'},
 'boards':{'skateboard':r'skateboards?|skateboarding','surfboard':r'surfboards?|surfing','snowboard':r'snowboards?|snowboarding','skis':r'skis|skiing'},
 'handheld':{'umbrella':r'umbrellas?','tennis racket':r'racquets?|rackets?','baseball bat':r'bats?','cell phone':r'phones?|cellphones?','laptop':r'laptops?','book':r'books?'}}
def choose():
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    rng=random.Random(527844)
    previous=set();images=set()
    for folder in ('binding','regions','furniture','support/confirm','support','support/observed','camera','scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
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
    people=r'\b(people|child|children|man|men|woman|women|persons?|boys?|girls?|lad(y|ies)|guys?|baby|kids?|couple|surfers?|riders?|skateboarders?|players?|snowboarders?|skiers?|bikers?|cyclists?|skaters?|batter)\b'
    verbs={'seating':r'sit|sat|sits|sitting|seated|resting|lounging',
           'riding':r'riders?|riding|rode|rides?|sitting|mounted|atop|on',
           'handheld':r'hold|holds|holding|swing|swings|swinging|hitting|hit|using|use|talking|reading|carrying|carries|looking|typing'}
    for group in [*GROUPS,'random']:
        start=len(rows)
        for r in captions:
            i=r['image_id']
            text=norm(r['caption'])
            if i in images or text in previous:continue
            attrs={}
            if group!='random':
                if 'person' not in accepted[i] or not re.search(people,text):continue
                if group in verbs and not re.search(r'\b('+verbs[group]+r')\b',text):continue
                target=next((k for k,v in GROUPS[group].items() if k in accepted[i] and re.search(r'\b('+v+r')\b',text)),None)
                if not target:continue
                attrs=dict(subject='person',surface=target)
            rows.append(dict(index=len(rows),group=group,image=i,caption_id=r['id'],text=r['caption'].strip(),
                          seeds=[rng.randrange(2**31) for _ in range(2)],**attrs))
            previous.add(text)
            images.add(i)
            if len(rows)==start+16:break
        assert len(rows)==start+16,(group,len(rows)-start)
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
