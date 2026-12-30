"""Draw a patch from the fitted model alone. Run from the directory containing round5."""
from round5.synthesize import root,arms,sample,np,json,cv2
from round5.wider import gen
from pathlib import Path
import argparse
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--method',choices=arms,default='context')
    p.add_argument('--cluster',type=int,help='Original cluster. Mutually exclusive with wider views')
    p.add_argument('--wide',type=int,choices=[1,2,3])
    p.add_argument('--seed',type=int,default=5109)
    p.add_argument('--count',type=int,default=16)
    args=p.parse_args()
    name=args.method
    k=json.loads((root/'ranking.json').read_text())[name][0] if args.cluster is None else args.cluster
    if args.wide:
        if args.cluster is not None:p.error('Wider models are available only for the named group per method')
        with np.load(root/name/'wide.npz') as f:v=gen(f['weights'][args.wide-1],args.count,args.seed)
    else:
        with np.load(root/name/'prior.npz') as f:
            j=np.flatnonzero(f['keys']==k)
            if not len(j):p.error('This cluster has no generator')
            v=sample(f['weights'][j[0]],args.count,args.seed)
    args.out.mkdir(exist_ok=True,parents=True)
    for j,a in enumerate(v):
        file=args.out/f'{name}_{k}_view{args.wide or 0}_{args.seed}_{j:03}.png'
        if not cv2.imwrite(str(file),a):raise IOError(file)
if __name__=='__main__':main()
