"""Freeze fresh validation captions without consulting the output of either model."""
import json,re,random,zipfile,hashlib
from pathlib import Path
from collections import defaultdict
OPEN=[
'A woman with a sleeping dog at her feet reading a book beside a window.',
'A silver kettle steaming on a stove in a sunlit farmhouse kitchen.',
'A pair of yellow kayaks pulled up on a rocky shore under a purple sky.',
'A barber cutting a man’s hair in front of a large mirror.',
'A yellow bus behind a red car waiting for a flock of sheep to cross.',
'A round birthday cake with five glowing candles next to a glass of milk.',
'A child under a green umbrella watching a paper boat float down the gutter.',
'A small airplane towing a banner that says WELCOME over a beach.',
'A panda made from folded newspaper on a dark wooden desk.',
'Three ceramic mugs hanging beneath a shelf of cookbooks.',
'An astronaut riding a brown horse through a desert of blue sand.',
'A watercolor of two swans swimming under a stone arch bridge.',
'An orange cat peering through the open door of a refrigerator.',
'A close-up of a brass compass resting on a folded map.',
'A long exposure of a train passing a lighthouse during a thunderstorm.',
'A tiny robot handing a flower to a girl in a yellow dress.']
def choose():
    def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
    rng=random.Random(6312541)
    previous=set();images=set()
    for folder in ('actors','binding','regions','furniture','support/confirm','support','support/observed','camera','scenery','structure','structure/colors','grammar','glyphs','interact','views','grounding','quilt','levels','forms','settings','articulation','relations','context','surface_parts'):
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
    for group,size in [('random',48),('relation',32)]:
        start=len(rows)
        for r in captions:
            i=r['image_id']
            text=norm(r['caption'])
            if i in images or text in previous:continue
            if group=='relation':
                if len(accepted[i])<2:continue
                if not re.search(r'\b(on top of|under|beneath|behind|in front of|next to|beside|holding|riding|wearing|on a|on the|carrying|above|below|inside|in a|in the)\b',text):continue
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
