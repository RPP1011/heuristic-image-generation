"""Small controlled language for assembling scene programs."""
import re

COLORS = {
    'red': (204, 35, 34), 'green': (38, 157, 61), 'blue': (32, 97, 218),
    'yellow': (245, 203, 28), 'purple': (137, 59, 191), 'orange': (235, 114, 20),
    'black': (44, 44, 46), 'white': (225, 225, 220), 'brown': (133, 76, 41),
    'pink': (248, 115, 171), 'teal': (16, 151, 141), 'gray': (136, 136, 137)
}
NUMBERS = dict(one=1, two=2, three=3, four=4)
ALIASES = {'computer keyboard': 'keyboard', 'computer mouse': 'mouse', 'tv remote': 'remote',
           'hair dryer': 'hair drier', 'people': 'person', 'knives': 'knife',
           'puppy': 'dog', 'kitten': 'cat', 'sofa': 'couch', 'plane': 'airplane',
           'motorbike': 'motorcycle', 'television': 'tv', 'bike': 'bicycle'}
REL = r'\b(?:to the )?(left of|right of|next to|beside|above|below|under|and|over)\b|,'
DIRECTION = {'left of': 'left', 'right of': 'right', 'under': 'below', 'over': 'above',
             'above': 'above', 'below': 'below'}


def vocabulary(names):
    lex = {k: k for k in names}
    lex.update({k: v for k, v in ALIASES.items() if v in names})
    for k, v in list(lex.items()):
        lex.setdefault(k + 's', v)
        if k.endswith(('s', 'sh', 'ch', 'x')):
            lex.setdefault(k + 'es', v)
    return lex


def parse(prompt, names):
    text = re.sub(r'\s+', ' ', prompt.strip().lower().rstrip('.'))
    text = re.sub(r'^(?:(?:a|an) )?(?:photo|photograph|image|picture|shot) of ', '', text)
    text = re.sub(r',\s*and\b', ' and', text)
    bg = re.search(r' on (?:a |an )?(\w+) (?:background|backdrop)$', text)
    if bg:
        if bg[1] not in COLORS:
            raise ValueError('Unknown background color')
        text = text[:bg.start()]
    lex = vocabulary(names)
    parts = re.split(REL, text)
    objects, direction = [], None
    for i in range(0, len(parts), 2):
        if i and parts[i-1] in DIRECTION:
            direction = DIRECTION[parts[i-1]]
        noun = re.sub(r'^(?:a|an|the) ', '', parts[i].strip())
        n = 1
        first, _, tail = noun.partition(' ')
        if first in NUMBERS or first.isdigit():
            n = NUMBERS.get(first) if first in NUMBERS else int(first)
            noun = tail
        color = None
        if noun not in lex:
            first, _, tail = noun.partition(' ')
            if first in COLORS:
                color, noun = first, tail
        if noun not in lex or not 1 <= n <= 4:
            raise ValueError('Unsupported description: ' + parts[i].strip())
        objects.extend([dict(name=lex[noun], color=color) for _ in range(n)])
    if len(objects) > 4 or (direction and len(objects) != 2):
        raise ValueError('Use 1–4 objects or one relation between two objects')
    return dict(objects=objects, direction=direction, background=bg[1] if bg else None)
