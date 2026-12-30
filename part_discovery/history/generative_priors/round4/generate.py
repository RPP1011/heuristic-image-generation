"""Generate from saved priors and fitted RGB weights. No photos or feature grids required."""
import argparse
from pathlib import Path
from round4.evaluate import model,names
from round4.decode import render,byte
import numpy as np,cv2
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('method',choices=names)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=41004)
    p.add_argument('--count',type=int,default=64)
    args=p.parse_args()
    if not 1<=args.count<=128:p.error('Pick 1 to 128 grids per batch')
    args.out.mkdir(parents=True,exist_ok=True)
    m=model(args.method)
    z=m.sample(m.load(),args.count,args.seed)
    assert np.isfinite(z).all()
    prefix=f'{args.method}_{args.seed}_{args.count}'
    np.save(args.out/(prefix+'.npy'),z)
    for j,g in enumerate(z):
        img=byte(render(g))
        if not cv2.imwrite(str(args.out/(prefix+f'_{j:03}.png')),img[:,:,::-1]):raise IOError(args.out)
if __name__=='__main__':main()
