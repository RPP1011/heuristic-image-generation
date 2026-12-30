"""Controlled subject substitutions and independently sampled COCO captions."""
from pathlib import Path
import json,random,zipfile,re
pairs=[
 ('bicycle','motorcycle','parked against a gray wall'),
 ('dog','cat','lying in a sunny garden'),
 ('horse','zebra','standing in tall grass'),
 ('truck','bus','on a narrow mountain road'),
 ('airplane','bird','flying through a cloudless sky'),
 ('boat','surfboard','floating on a quiet lake'),
 ('sheep','cow','on a rocky hillside'),
 ('elephant','giraffe','near a watering hole'),
 ('bear','dog','walking through a snowy forest'),
 ('bird','cat','perched on a wooden fence'),
 ('car','train','moving through an industrial district'),
 ('banana','carrot','on a kitchen counter'),
 ('pizza','sandwich','on a cafe table'),
 ('bottle','vase','on a shelf beside a window'),
 ('backpack','suitcase','on a railway platform'),
 ('cup','bowl','on a polished wooden table'),
 ('bench','chair','under an old oak tree'),
 ('laptop','tv','in an empty office'),
 ('kite','umbrella','on a windswept beach'),
 ('stop sign','traffic light','at a city intersection')
]
multi=[
 ('A dog running past a bicycle on a trail.',['dog','bicycle']),
 ('A red apple to the left of an orange on the table.',['apple','orange']),
 ('A black car waiting behind a bus.',['car','bus']),
 ('A white horse standing beside a cow in a meadow.',['horse','cow']),
 ('A bird landing on a park bench.',['bird','bench']),
 ('A suitcase beside a backpack on the floor.',['suitcase','backpack']),
 ('A laptop next to a steaming cup on a walnut desk.',['laptop','cup']),
 ('A person walking a dog past a storefront.',['person','dog'])
]
def main():
    R=random.Random(50213)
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
