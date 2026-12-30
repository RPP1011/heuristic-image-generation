"""Small geometric smoke test without a dataset."""
import numpy as np
from grammar import learn, expand
from codec import best, decode, unpack, dictionary
from evaluate import render
rng=np.random.default_rng(713)
rows=[]
for i in range(180):
    x,y=rng.integers(4,20,size=2)
    rows.append([(int(rng.integers(4,6)),int(x+8*k),int(y+rng.integers(0,3))) for k in range(5)])
rules=unpack(dictionary(learn(rows[:120])))
assert any(i>=8 or j>=8 for i,j,*_ in rules)
for row in rows[120:]:
    nodes,bits=best(row,rules)
    assert len(bits)<7+16*len(row)
    recovered=decode(bits,rules)
    assert recovered==sorted(row)
    assert (render(recovered)==render(row)).all()
print('Round trip passed for 60 unseen examples.')
