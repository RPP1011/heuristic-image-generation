"""A fixed challenge set. The generator receives only a sentence and seed."""
import random,json
from pathlib import Path

PAIRS=[
 ('cat','suitcase'),('dog','chair'),('apple','book'),('cup','laptop'),
 ('bear','bench'),('bird','bicycle'),('donut','cake'),('banana','pizza'),
 ('backpack','bed'),('vase','microwave'),('cell phone','skateboard'),('keyboard','couch'),
 ('bus','truck'),('elephant','horse'),('zebra','giraffe'),('sheep','cow'),
 ('toaster','oven'),('umbrella','chair'),('clock','book'),('cup','vase'),
 ('cat','dog'),('car','bicycle'),('train','airplane'),('apple','banana')]
def article(w):return ('an ' if w[0] in 'aeiou' else 'a ')+w
def main():
    rng=random.Random(84529)
    rows=[]
    for i,(a,b) in enumerate(PAIRS):
        seeds=[rng.randrange(2**31) for _ in range(2)]
        # Fixed pair order for ground truth. The prompt reverses semantic roles.
        rel=['on top of','is resting on','sits atop'][i%3] if i<12 else (
            'to the left of' if i<18 else 'directly above')
        for flip,(x,y) in enumerate([(a,b),(b,a)]):
            s=article(x)+' '+rel+' '+article(y)+'.'
            rows.append(dict(index=len(rows),pair=i,reverse=flip,first=x,second=y,
                       relation='on' if i<12 else 'left' if i<18 else 'above',
                       text=s[0].upper()+s[1:],seeds=seeds))
    Path('pairs.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':main()
