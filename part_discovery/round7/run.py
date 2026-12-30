"""Render an original and edited sample at the same input."""
from round7.editor import *
import argparse
p=argparse.ArgumentParser()
inp=p.add_mutually_exclusive_group()
inp.add_argument('--seed',type=int,default=6821)
inp.add_argument('--z',nargs=6,type=float)
p.add_argument('--separation',type=float,default=1.)
p.add_argument('--scale',type=float,default=1.)
p.add_argument('--swap',action='store_true')
p.add_argument('--skip-repair',action='store_true')
p.add_argument('--out',default='comparison.png')
args=p.parse_args()
if not (.85<=args.separation<=1.20 and .85<=args.scale<=1.15):p.error('This local field supports spacing 0.85–1.20 and scale 0.85–1.15.')
s=load()
z=np.array(args.z) if args.z is not None else .55*np.random.default_rng(args.seed).normal(size=6)
before=edit(s,z)[0]
after,start,dest=edit(s,z,separation=args.separation,scale=args.scale,mode='swap' if args.swap else None,feedback=True,repair=not args.skip_repair)
print('Input',z.tolist(),'Appearance group indices',start,dest)
assert cv2.imwrite(args.out,np.hstack([before,after]))
