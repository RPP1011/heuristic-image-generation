"""Controlled subject substitutions and independently sampled COCO captions."""
from pathlib import Path
import json,random,zipfile,re
pairs=[
 ('cat','dog','napping on a rug near the sofa'),
 ('giraffe','elephant','walking through a field at dawn'),
 ('cow','horse','standing near a country road'),
 ('motorcycle','bicycle','leaning against a brick building'),
 ('car','bus','waiting at a street corner'),
 ('truck','train','beneath a cloudy evening sky'),
 ('sheep','zebra','walking along a river bank'),
 ('boat','airplane','near a rocky shore at sunset'),
 ('bear','bird','in a snowy forest clearing'),
 ('bench','chair','on a patio overlooking the ocean'),
 ('cup','bottle','standing on a cafe table'),
 ('cake','pizza','on a kitchen counter by the window'),
 ('banana','apple','lying on a wooden desk'),
 ('backpack','handbag','on the floor of a bedroom'),
 ('suitcase','skateboard','in an empty parking lot'),
 ('teddy bear','potted plant','on a shelf beside the window'),
 ('vase','wine glass','on a table in a dining room'),
 ('clock','tv','on the wall of an office'),
 ('umbrella','surfboard','on the sand near the waves'),
 ('stop sign','fire hydrant','in a quiet neighborhood')
]
multi=[
 ('A cat to the right of a dog on the grass.',['cat','dog']),
 ('A red car parked next to a blue bus.',['car','bus']),
 ('A giraffe and an elephant at a watering hole.',['giraffe','elephant']),
 ('A cup beside an apple on a kitchen table.',['cup','apple']),
 ('A teddy bear in front of a suitcase.',['teddy bear','suitcase']),
 ('A bicycle to the left of a wooden bench.',['bicycle','bench']),
 ('A person holding a red surfboard by the ocean.',['person','surfboard']),
 ('A vase to the left of a clock on a shelf.',['vase','clock'])
]
def main():
    R=random.Random(761323)
    rows=[]
    def seeds():return [R.randrange(2**31) for _ in range(2)]
    for j,(a,b,tail) in enumerate(pairs):
        s=seeds()
        for noun in (a,b):
            text=('An ' if noun[0] in 'aeiou' else 'A ')+noun+' '+tail+'.'
            rows.append(dict(group='subject',pair=j,text=text,seeds=s,expected=[noun]))
    for text,targets in multi:
        rows.append(dict(group='multiple',text=text,expected=targets,seeds=seeds()))
    with zipfile.ZipFile('anno.zip') as z:
        def annotations(split):return json.loads(z.read('annotations/captions_'+split+'2017.json'))['annotations']
        def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
        train={norm(r['caption']) for r in annotations('train')}
        pool=sorted(annotations('val'),key=lambda r:r['id'])
        R.shuffle(pool)
        seen=set()
        for r in pool:
            if r['image_id'] in seen or norm(r['caption']) in train:continue
            seen.add(r['image_id'])
            rows.append(dict(group='val',image=r['image_id'],caption_id=r['id'],text=r['caption'].strip(),seeds=seeds()))
            if len(rows)==64:break
        assert not [p for p in rows if norm(p['text']) in train]
    for j,r in enumerate(rows):r['index']=j
    Path('prompts.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
