"""Further paired prompts, chosen after the spacing follow-up and before rendering."""
from pathlib import Path
import json,random
terms=[
 ('A man','riding','an elephant'),('A woman','riding','a skateboard'),
 ('A person','riding','a surfboard'),('A woman','holding','a book'),
 ('A person','holding','a bottle'),('A man','holding','a cup'),
 ('A woman','holding','a cell phone'),('A man','holding','a kite'),
 ('A dog','on top of','a couch'),('A laptop','on top of','a dining table'),
 ('A book','on top of','a bed'),('A cat','on top of','a chair'),
 ('A banana','inside','a bowl'),('A cat','inside','a suitcase'),
 ('A person','inside','a car'),('A dog','inside','a boat')]
if __name__=='__main__':
    rng=random.Random(3182153)
    rows=[]
    for i,(a,word,b) in enumerate(terms):
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for op in (word,'standing beside' if i<8 else 'next to'):
            rows.append(dict(index=len(rows),pair=i,group='action' if i<8 else 'support',
                 text=f'{a} {op} {b}.',edit=op,seeds=seeds))
    Path('confirm.json').write_text(json.dumps(rows,indent=1)+'\n')