"""Paired interventions. Distinct from the broad sample of existing natural prompts."""
import json,random,zipfile
from pathlib import Path
PAIRS={'bicycle':('riding','a quiet street','a river','a brick wall'),
       'horse':('riding','a field','a country road','the beach'),
       'skateboard':('riding','a city street','a skate park','a concrete wall'),
       'bench':('sitting on','a garden','a city park','a walkway'),
       'chair':('sitting on','a living room','a large window','a wooden door'),
       'umbrella':('holding','a city street','the sea','a red building'),
       'suitcase':('holding','a train station','an airport','a stone wall'),
       'baseball bat':('holding','a field','a fence','a stadium')}
def main():
    rng=random.Random(810342)
    rows=[]
    for name,(action,*places) in PAIRS.items():
        article='an' if name=='umbrella' else 'a'
        for j,context in enumerate(['near '+places[0],'close to '+places[1],'in front of '+places[2],
                                  'in the early morning','in bright afternoon sunlight','outdoors on a cloudy day']):
            who=['A woman','A man','A person','A man','A woman','A person'][j]
            seeds=[rng.randrange(2**31) for i in range(2)]
            for role in (action,'standing beside'):
                text=f'{who} is {role} {article} {name} {context}.'
                rows.append(dict(index=len(rows),text=text,props=[name],group=role,seeds=seeds))
    assert len(set(p['text'].lower() for p in rows))==96
    used=set(json.loads(Path('exclude.json').read_text())['text'])
    used.update(p['text'].lower() for p in json.loads(Path('holdout.json').read_text()))
    with zipfile.ZipFile('anno.zip') as z:
        used.update(p['caption'].lower().strip() for p in json.load(z.open('annotations/captions_train2017.json'))['annotations'])
    assert not any(p['text'].lower() in used for p in rows)
    Path('focus.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':main()
