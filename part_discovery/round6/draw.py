"""Draw a new sample grid from saved coefficients without source images."""
from round6.parents import *
import argparse
p=argparse.ArgumentParser()
p.add_argument('--model',default='recur0',choices=sorted(f.stem for f in (R/'models').glob('*.npz')))
p.add_argument('--control',action='store_true')
p.add_argument('--seed',type=int,default=8023)
p.add_argument('--scale',type=float,default=.55)
p.add_argument('--out',default='new_draws.png')
a=p.parse_args()
f=np.load(R/'models'/(a.model+'.npz'))
x=sample(f['control' if a.control else 'fit'],a.seed,scale=a.scale)
assert cv2.imwrite(a.out,np.vstack([np.hstack(x[i:i+4]) for i in range(0,16,4)]))
