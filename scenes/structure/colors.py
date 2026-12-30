"""Separate part-color reversal suite. Both words and both nouns stay constant."""
from pathlib import Path
import json,random
CASES=[('bicycle','wheels','saddle'),('chair','legs','seat'),('car','wheels','roof'),
       ('dog','ears','body'),('bench','legs','seat'),('bottle','cap','body'),
       ('cell phone','screen','bezel'),('laptop','keyboard','screen'),
       ('handbag','handle','body'),('scissors','handle','blade'),
       ('vase','neck','body'),('knife','blade','handle')]
def main():
    rng=random.Random(91731);rows=[]
    for name,a,b in CASES:
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for x,y in [('red','blue'),('blue','red')]:
            phrase=('' if a.endswith('s') else 'a ')+x+' '+a+' and a '+y+' '+b
            rows.append(dict(index=len(rows),text='A '+name+' with '+phrase+'.',seeds=seeds,
               name=name,parts=[a.rstrip('s'),b],colors=[x,y]))
    path=Path('colors');path.mkdir(exist_ok=True)
    (path/'prompts.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
