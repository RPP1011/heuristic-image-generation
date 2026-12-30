"""Controlled subject substitutions and independently sampled COCO captions."""
from pathlib import Path
import json,random,zipfile,re
pairs=[
 ('cat','dog','resting on the kitchen floor'),
 ('giraffe','elephant','in a dry grassland'),
 ('cow','horse','near a wooden fence'),
 ('motorcycle','bicycle','outside a train station'),
 ('car','bus','crossing a concrete bridge'),
 ('truck','train','near a line of pine trees'),
 ('sheep','zebra','on a grassy slope'),
 ('boat','airplane','on a frozen lake'),
 ('bear','bird','by a stream in the woods'),
 ('bench','chair','under the afternoon sky'),
 ('cup','bottle','on a restaurant counter'),
 ('cake','pizza','on a dining table'),
 ('banana','apple','in a bright kitchen'),
 ('backpack','handbag','on a wooden floor'),
 ('suitcase','skateboard','sitting on a concrete sidewalk'),
 ('teddy bear','potted plant','next to a sunlit window'),
 ('vase','wine glass','on a dark shelf'),
 ('clock','tv','against a white wall'),
 ('umbrella','surfboard','beside the sea'),
 ('stop sign','fire hydrant','by an empty street')
]
multi=[
 ('A dog and a cat waiting in the hallway.',['dog','cat']),
 ('A blue truck passing a small red car.',['truck','car']),
 ('A horse beside a zebra at a stream.',['horse','zebra']),
 ('A slice of pizza next to a bottle of soda.',['pizza','bottle']),
 ('A teddy bear sitting next to a backpack.',['teddy bear','backpack']),
 ('A skateboard lying in front of a bench.',['skateboard','bench']),
 ('A person holding a yellow umbrella in the rain.',['person','umbrella']),
 ('A laptop to the right of a potted plant.',['laptop','potted plant'])
]
def main():
    R=random.Random(370912)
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
