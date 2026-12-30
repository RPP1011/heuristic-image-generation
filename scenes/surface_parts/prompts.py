"""A new prompt set for the frozen surface study, independent of GenEval."""
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile


PAIRS=[
    ('A blue umbrella above a red chair.', 'A red chair above a blue umbrella.'),
    ('A green bowl left of a yellow apple.', 'A green apple left of a yellow bowl.'),
    ('A black dog running after a white cat in a garden.',
     'A white cat running after a black dog in a garden.'),
    ('A child wearing a backpack beside a bicycle on a sidewalk.',
     'A child riding a bicycle past a backpack on the sidewalk.'),
    ('An orange on a white plate with two forks.', 'Two oranges on a white plate with one fork.'),
    ('A horse standing beside a truck on a dusty road at sunset.',
     'A horse standing beside a truck on a snowy road at dawn.')
]
OPEN=[
    'An ink sketch of a spiral staircase seen from the top.',
    'A photo of a frosted window, a candle and a wool blanket at twilight.',
    'A tiny glass submarine floating inside a goldfish bowl.',
    'A red paper kite flying above a misty valley between two mountains.',
    'An otter playing a violin on a floating wooden stage.',
    'A clay teapot shaped like a sleeping dragon with steam curling from its nose.',
    'An overhead shot of ripe peaches and raspberries on a blue gingham tablecloth.',
    'A vintage travel poster of a tram passing a row of palm trees.'
]


def make():
    out=[dict(text=t,group='paired',pair=j) for j,pair in enumerate(PAIRS) for t in pair]
    out.extend(dict(text=t,group='open') for t in OPEN)
    norm=lambda s:' '.join(re.findall('[a-z0-9]+',s.lower()))
    with ZipFile('anno.zip') as f:
        caps=json.load(f.open('annotations/captions_val2017.json'))['annotations']
        train={norm(a['caption']) for a in json.load(f.open('annotations/captions_train2017.json'))['annotations']}
    loc=Path('../context/prompts.json')
    prev=json.loads((loc if loc.is_file() else Path('previous.json')).read_text())
    seen={norm(p['text']) for p in prev}|train
    assert not seen.intersection(norm(p['text']) for p in out)
    images=set()
    random.Random(483728).shuffle(caps)
    for row in caps:
        if row['image_id'] in images or norm(row['caption']) in seen:
            continue
        images.add(row['image_id'])
        out.append(dict(text=row['caption'].strip(),group='val',id=row['id']))
        if len(images)==12:
            break
    for i,p in enumerate(out):
        p.update(index=i,seeds=[495031+2*i,495032+2*i])
    Path('prompts.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    make()
