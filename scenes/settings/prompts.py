"""Same nouns, different places. COCO text sample is unfiltered by our parser."""
import json,random,zipfile,re
from pathlib import Path
pairs=[
 ('A woman walking','on a sandy beach','down a city street'),
 ('A boy running','across a snowy hillside','across a grassy field'),
 ('A dog','in a forest','in a living room'),
 ('A bicycle','on a sidewalk','beside a lake'),
 ('A horse','in a green pasture','on a dirt road'),
 ('A man standing','in a kitchen','at the ocean shore'),
 ('A red car','on a highway','in a snowy parking lot'),
 ('A cat sitting','on a wooden floor','on a lawn'),
 ('A bench','in the mountains','in front of a brick building'),
 ('A child holding a kite','on the beach','in a park'),
 ('A young man riding a bicycle','along a city road','on a wooded trail'),
 ('A woman carrying an umbrella','in the snow','along a busy street'),
 ('Two birds','over the sea','in the woods'),
 ('A boat','on the water','on the sand'),
 ('A white truck','in a field','on an urban street'),
 ('An elephant','in a river','near a stone wall'),
 ('A man riding a horse','on a beach','in the snow'),
 ('A chair','in a bedroom','in a garden'),
 ('A tennis player','on a clay court','on a grass court'),
 ('A small airplane','against a blue sky','on a runway')
]
extra=[
 'A tiny glass lighthouse on a rocky cliff at sunset.',
 'A steam train crosses a bridge over a deep green valley.',
 'A fox in a snowy pine forest under the northern lights.',
 'An astronaut reading a book in a quiet library.',
 'Three orange umbrellas reflected in a wet cobblestone plaza.',
 'A waterfall cascading into a pool behind a wooden cabin.',
 'An oil painting of lavender fields beneath storm clouds.',
 'A black cat curled up on a windowsill overlooking a harbor.'
]
def main():
    rng=random.Random(8059)
    rows=[]
    def seeds():return [rng.randrange(2**31) for _ in range(2)]
    for i,(a,b,c) in enumerate(pairs):
        s=seeds()
        for suffix in (b,c):
            rows.append(dict(group='places',pair=i,text=a+' '+suffix+'.',seeds=s))
    for text in extra:rows.append(dict(group='open',text=text,seeds=seeds()))
    with zipfile.ZipFile('anno.zip') as z:
        def read(split):return json.loads(z.read('annotations/captions_'+split+'2017.json'))['annotations']
        def norm(s):return ' '.join(re.findall('[a-z0-9]+',s.lower()))
        train={norm(r['caption']) for r in read('train')}
        pool=sorted(read('val'),key=lambda x:x['id'])
        rng.shuffle(pool)
        seen=set()
        for r in pool:
            if norm(r['caption']) in train or r['image_id'] in seen:continue
            seen.add(r['image_id'])
            rows.append(dict(group='val',text=r['caption'].strip(),image=r['image_id'],caption_id=r['id'],seeds=seeds()))
            if len(rows)==64:break
        assert not [r for r in rows if norm(r['text']) in train]
    for i,r in enumerate(rows):r['index']=i
    Path('prompts.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
