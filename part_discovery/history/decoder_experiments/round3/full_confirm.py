"""Additional evaluation of frozen inversion weights on car scenes."""
from round3.expand.run import NAMES,decode,assess,prequant,ROOT
from round3.shared import cases,source,target
import numpy as np
bank=dict(np.load(ROOT/'full_weights.npz'))
rows=cases('confirm')
images={k:[] for k in NAMES}
for i,_,_ in rows:
    rgb=source(i)
    for k,a in decode(rgb,prequant(rgb,168),bank).items():images[k].append(a)
assess(images,[target(i) for i,_,_ in rows],'full_confirm')
