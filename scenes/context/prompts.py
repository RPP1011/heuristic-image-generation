"""Fixed text-only evaluation. Hold out images and labels for the evaluation split."""
import json
from pathlib import Path
import random
from zipfile import ZipFile
import re

# Set before fitting or inspecting the new model. Kept separate from development.
SETS = {
    'settings': [
        'A yellow bus parked on an empty road in the mountains.',
        'A close-up of a white coffee cup on a wooden table in a sunlit kitchen.',
        'A sailboat drifting across deep blue water near the shore.',
        'A dog in the snow, dark pine trees in the background.',
        'A family of elephants walking through dry grass.',
        'A bicycle leaning against a red brick wall on a narrow street.',
    ],
    'relations': [
        'A black cat sleeping on a couch next to a blue cushion.',
        'A child in a helmet riding a bicycle on a path through a park.',
        'A bird perched on the handle of a suitcase at a station.',
        'A person with a red umbrella walking along a rainy sidewalk.',
        'A dog catching a yellow frisbee in midair.',
        'Two horses standing side by side behind a white fence.',
    ],
    'binding': [
        'A purple umbrella to the left of a green bench.',
        'A red apple and a yellow banana in a white bowl.',
        'A green bottle to the right of a pink vase.',
        'Three orange carrots on a dark blue plate.',
        'A blue car in front of a yellow truck.',
        'Two white sheep on a grassy hill under a cloudy sky.',
    ],
    'open': [
        'An astronaut tending a garden of glowing mushrooms on the Moon.',
        'A watercolor painting of a stone bridge over a river at dawn.',
        'A stained glass window showing a golden bird among roses.',
        'A red panda reading a tiny book in a candlelit library.',
        'A quiet city skyline reflected in a puddle at night.',
        'A lighthouse made of white porcelain on a black velvet cloth.',
    ]
}
DEV = ['A horse grazing in a field', 'A red car on a road through the mountains',
       'A dog on the beach', 'A bicycle on a city street', 'A slice of pizza on a table',
       'A large jet airplane flying in a cloudy sky', 'A cat on a bed', 'An elephant at a watering hole']


def rows():
    prompts = [dict(group=g, text=text) for g, ss in SETS.items() for text in ss]
    with ZipFile('anno.zip') as f:
        caps = json.load(f.open('annotations/captions_val2017.json'))['annotations']
        training = json.load(f.open('annotations/captions_train2017.json'))['annotations']
    norm = lambda x: ' '.join(re.findall('[a-z0-9]+', x.lower()))
    train = {norm(c['caption']) for c in training}
    assert not any(norm(p['text']) in train for p in prompts)
    seen = set()
    random.Random(997014).shuffle(caps)
    for row in caps:
        if row['image_id'] in seen or norm(row['caption']) in train:
            continue
        prompts.append(dict(group='coco_val', text=row['caption'].strip(), id=row['id']))
        seen.add(row['image_id'])
        if len(seen) == 24:
            break
    for i, p in enumerate(prompts):
        p.update(index=i, seeds=[83921 + 2*i, 83922 + 2*i])
    return prompts


if __name__ == '__main__':
    Path('prompts.json').write_text(json.dumps(rows(), indent=2)+'\n')
