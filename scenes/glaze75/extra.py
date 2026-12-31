"""Reserve additional unused color reversals for confirmation after developing on the primary set."""
from plan import read,save
from pathlib import Path
import re,random
def main():
    old=read('natural')
    used=set(r['text'].strip().lower() for r in old+read('holdout'))
    # Earlier prompts in this project use other datasets. Also exclude exact text seen before.
    for name in ["motif/holdout.json","motif/confirm/holdout.json","splice55/holdout.json","stencil/holdout.json","stencil/natural.json","stencil/focus.json","pivot57/holdout.json","pivot57/natural.json","graft58/holdout.json","graft58/natural.json","graft58/focus.json","contrast59/holdout.json","contrast59/natural.json","contrast59/focus.json","stream62/holdout.json","stream62/focus.json","scope63/contrast.json","scope63/confirm.json","gesture64/holdout.json","gesture64/natural.json","vista65/holdout.json","vista65/natural.json","constellation66/holdout.json","constellation66/natural.json","constellation66/focus.json","contour67/holdout.json","contour67/natural.json","lexicon68/holdout.json","lexicon68/natural.json","lexicon68/focus.json","attach69/holdout.json","attach69/natural.json","attach69/focus.json","marks70/holdout.json","marks70/natural.json","alloy71/holdout.json","alloy71/natural.json","tessera72/holdout.json","tessera72/natural.json","grip73/holdout.json","grip73/natural.json","fresco74/holdout.json","fresco74/natural.json"]:
        f=Path('..',name)
        import json
        for r in json.loads(f.read_text()):
            if 'text' in r:used.add(r['text'].strip().lower())
    lines={s.strip():i for i,s in enumerate(Path('color.txt').read_text().splitlines())}
    pool=list(lines)
    rng=random.Random(751051);rng.shuffle(pool)
    items=[]
    for t in pool:
        # Restrict to simple two-object clauses for the controlled transfer check.
        m=re.fullmatch(r'a (\w+) (.+) and a (\w+) (.+)',t)
        if not m:continue
        a,n,b,k=m.groups()
        if a==b or n==k:continue
        if not all(c in 'red green blue yellow white black pink purple gray grey orange brown'.split() for c in (a,b)):continue
        swapped=f'a {b} {n} and a {a} {k}'
        if swapped not in lines or t.lower() in used or swapped.lower() in used:continue
        seeds=[rng.randrange(2**31) for j in range(2)]
        for s in (t,swapped):
            used.add(s.lower())
            items.append(dict(text=s,seeds=seeds,index=len(items),color_row=lines[s]))
        if len(items)==48:break
    assert len(items)==48
    save('extra',items)
if __name__=='__main__':main()
