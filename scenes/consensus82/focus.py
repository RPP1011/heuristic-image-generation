"""Matched counterfactuals. Each pair uses the same two seeds and subject list."""
import random,json
from pathlib import Path
def make():
    rng=random.Random(8294501)
    rows=[]
    def add(tag,pair,templates,choices):
        group=len(rows)//2
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for label in choices:
            rows.append(dict(index=len(rows),group=group,text=templates.replace('@',label),seeds=seeds,pair=pair,task=tag,label=label))
    pairs=[('cat','backpack'),('cup','book'),('giraffe','zebra'),('skateboard','bicycle'),
        ('laptop','vase'),('potted plant','chair'),('car','motorcycle'),('cake','bottle'),
        ('suitcase','bench'),('dog','horse'),('apple','orange'),('baseball bat','tennis racket'),
        ('fire hydrant','truck'),('banana','bowl'),('clock','toaster'),('elephant','cow'),
        ('bird','boat'),('kite','bus'),('airplane','train'),('umbrella','bench'),
        ('broccoli','carrot'),('donut','pizza'),('bottle','sandwich'),('scissors','knife'),
        ('clock','chair'),('vase','couch'),('remote','keyboard'),('fork','bowl'),
        ('toothbrush','cup'),('surfboard','skateboard'),('cell phone','mouse'),('suitcase','book')]
    for i,(a,b) in enumerate(pairs):
        noun=lambda w:('an ' if w[0] in 'aeiou' else 'a ')+w if w!='scissors' else 'a pair of scissors'
        s=noun(a).capitalize()+' is '+('to the @ of ' if i<16 else 'directly @ ')+noun(b)+'.'
        add('horizontal' if i<16 else 'vertical',[a,b],s,['left','right'] if i<16 else ['above','below'])
    return rows
if __name__=='__main__':
    rows=make()
    assert len({r['text'] for r in rows})==64
    Path('focus.json').write_text(json.dumps(rows,indent=1)+'\n')
