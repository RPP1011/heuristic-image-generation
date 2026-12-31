"""Counterfactual pairs. Share seed, subject, setting, adjectives and noun."""
import json,random
from pathlib import Path
def build():
    rng=random.Random(690133)
    hats=['hat','helmet','baseball cap','cowboy hat','turban','top hat','sunhat','crown','headband','hat','helmet','baseball cap']
    props=['bottle','book','cup','cell phone','umbrella','suitcase','handbag','tennis racket','frisbee','apple','teddy bear','banana']
    rows=[]
    for i,name in enumerate(hats+props):
        person=['woman','man','person'][i%3]
        tone=['red','green','blue','black','yellow','purple','orange','white'][i%8]
        where=['outside','in a park','near a lake','in a field'][i%4]
        seed=[rng.randrange(2**31) for _ in range(2)]
        for op in (['wearing','holding'] if i<len(hats) else ['holding','standing beside']):
            article='an' if tone=='orange' else 'a'
            text=f'A {person} {op} {article} {tone} {name} {where}.'
            rows.append(dict(index=len(rows),text=text,seeds=seed,group=i,relation=op,object=name,
                             pair=['person']+([name] if i>=len(hats) else [])))
    assert len({r['text'] for r in rows})==48
    Path('focus.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':build()
