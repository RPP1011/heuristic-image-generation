"""Matched counterfactuals. Each pair uses the same two seeds and subject list."""
import random,json
from pathlib import Path
def make():
    rng=random.Random(8190144)
    rows=[]
    def add(tag,pair,templates,choices):
        group=len(rows)//2
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for label in choices:
            rows.append(dict(index=len(rows),group=group,text=templates.replace('@',label),seeds=seeds,pair=pair,task=tag,label=label))
    for prop,subject in [
        ('bicycle','A man in a rain jacket is @ beside a bicycle along a quiet road.'),
        ('dog','A woman is @ beside her dog in the park.'),
        ('skateboard','A young man in a red shirt is @ near a skateboard on concrete.'),
        ('suitcase','A traveler wearing a coat is @ next to a suitcase at the airport.'),
        ('boat','A man in a blue sweater is @ beside a boat on the sand.'),
        ('horse','A woman in jeans is @ near a horse in a meadow.'),
        ('umbrella','A person in a jacket is @ beside a large umbrella.'),
        ('car','A man with a brown jacket is @ next to a car on the roadside.'),
        ('bench','A woman wearing green is @ by a park bench.'),
        ('motorcycle','A person in a black coat is @ beside a motorcycle on the street.'),
        ('chair','A man in a gray shirt is @ next to a wooden chair.'),
        ('cat','A woman in a yellow sweater is @ beside a cat indoors.'),
        ('surfboard','A man in a long coat is @ next to a surfboard outside a shop.'),
        ('backpack','A person in a red sweater is @ near a backpack on a mountain.'),
        ('frisbee','A woman in sportswear is @ near a frisbee in the grass.'),
        ('bus','A man wearing a green coat is @ beside a bus in town.')]:
        add('posture',['person',prop],subject,['sitting','standing'])
    for i,(a,b) in enumerate([('dog','bicycle'),('vase','book'),('cat','chair'),('bottle','cup'),
        ('suitcase','backpack'),('banana','apple'),('teddy bear','clock'),('car','bus'),
        ('kite','boat'),('bird','car'),('clock','couch'),('bottle','bowl'),
        ('book','cup'),('scissors','toothbrush'),('spoon','fork'),('cell phone','laptop')]):
        noun=lambda w:('an ' if w[0] in 'aeiou' else 'a ')+w if w!='scissors' else 'a pair of scissors'
        s=noun(a).capitalize()+' is '+('to the @ of ' if i<8 else 'directly @ ')+noun(b)+'.'
        add('horizontal' if i<8 else 'vertical',[a,b],s,['left','right'] if i<8 else ['above','below'])
    return rows
if __name__=='__main__':
    rows=make()
    assert len({r['text'] for r in rows})==64
    Path('focus.json').write_text(json.dumps(rows,indent=1)+'\n')
