"""Freeze contrasts, seeds and a sample of unseen captions before rendering."""
from pathlib import Path
import random
import json
import re

pairs=[
    ('A person riding a bicycle.', 'A person standing beside a bicycle.'),
    ('A man rides a horse.', 'A man walks beside a horse.'),
    ('A woman riding a motorcycle.', 'A woman standing next to a motorcycle.'),
    ('A rider sitting astride an elephant.', 'A rider walking alongside an elephant.'),
    ('A man in blue sitting on a bench.', 'A man in blue standing beside a bench.'),
    ('A girl sitting on a chair.', 'A girl standing by a chair.'),
    ('A person holding an umbrella.', 'A person standing beside an umbrella.'),
    ('A gentleman carrying a suitcase.', 'A gentleman standing beside a suitcase.'),
    ('A woman holds a cup.', 'A woman stands beside a cup.'),
    ('A boy carrying a teddy bear.', 'A boy standing beside a teddy bear.'),
    ('A person holding a red bottle.', 'A person standing beside a red bottle.'),
    ('A man holding a tennis racket.', 'A man standing beside a tennis racket.'),
    ('A woman running down the street.', 'A woman walking down the street.'),
    ('A man jumping on the lawn.', 'A man standing on the lawn.'),
    ('A boy sitting in the park.', 'A boy running in the park.'),
    ('A young person throwing a ball.', 'A young person holding a ball.'),
    ('A person sitting near a dog.', 'A person walking near a dog.'),
    ('A lady standing on a beach.', 'A lady running on a beach.'),
    ('A man in the middle of a jump.', 'A man in the middle of a walk.'),
    ('A person swinging a baseball bat.', 'A person carrying a baseball bat.')
]
def main():
    rows=[]
    rng=random.Random(60234)
    def seeds():return [rng.randrange(2**31) for _ in range(2)]
    for i,pair in enumerate(pairs):
        s=seeds()
        for t in pair:
            rows.append(dict(group=('ride or sit' if i<6 else 'carry' if i<12 else 'motion'),pair=i,seeds=s,text=t))
    val=json.loads(Path('validation.json').read_text())
    choices=[r for r in val if re.search(r'\b(person|man|woman|boy|girl|player|lady|guy)\b',r['text'],re.I)]
    for r in rng.sample(choices,16):
        rows.append(dict(group='COCO val',text=r['text'],image=r['image'],caption_id=r['caption_id'],seeds=seeds()))
    for i,p in enumerate(rows):p['index']=i
    Path('prompts.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':main()
