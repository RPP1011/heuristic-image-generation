"""Prespecified interventions with shared noise per pair. No evaluation inputs."""
import random,json
from pathlib import Path
templates={
    'tint':[
        'A {} backpack to the left of a gray bench.',
        'A {} cup to the left of a gray laptop.',
        'A {} bus to the left of a gray truck.',
        'A {} umbrella to the left of a gray suitcase.',
        'A {} couch to the left of a gray vase.',
        'A {} kite to the left of a gray airplane.',
        'A {} motorcycle to the left of a gray car.',
        'One {} apple to the left of a gray bottle.'],
    'direction':[
        'A pink handbag to the {} of a black suitcase.',
        'A gray horse to the {} of a red bicycle.',
        'A blue boat to the {} of a yellow bird.',
        'A spotted giraffe to the {} of a zebra.',
        'A white bear to the {} of a brown dog.',
        'A green bottle to the {} of a cup.',
        'A red clock to the {} of a small TV.',
        'A yellow banana to the {} of a white bowl.'],
    'action':[
        'A woman {} a motorcycle.',
        'A man {} a horse.',
        'A person {} a bicycle.',
        'A woman {} an umbrella.',
        'A man {} a tennis racket.',
        'A person {} a suitcase.',
        'A man {} a baseball bat.',
        'A woman {} a frisbee.'],
    'support':[
        'A cat {} a couch.',
        'A dog {} a bed.',
        'A white cup {} a dining table.',
        'A laptop {} a bench.',
        'A cat {} a sink.',
        'An apple {} a bowl.',
        'A dog {} a suitcase.',
        'A person {} a boat.']}
def build():
    rows=[]
    rng=random.Random(813409)
    for g,items in templates.items():
        for i,t in enumerate(items):
            edits={'tint':['red','blue'],'direction':['left','right'],
                   'action':['riding' if i<3 else 'holding','standing beside'],
                   'support':['on top of' if i<4 else 'inside','next to']}[g]
            seeds=[rng.randrange(2**31) for _ in range(2)]
            for word in edits:
                j=len(rows)
                rows.append(dict(index=j,pair=j//2,group=g,text=t.format(word),edit=word,seeds=seeds))
    assert len(set(r['text'] for r in rows))==64
    return rows
if __name__=='__main__':
    Path('contrast.json').write_text(json.dumps(build(),indent=1)+'\n')