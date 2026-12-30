"""Generate one native-size RGB image without training photos."""
import argparse
from denoise import *
from PIL import Image
p=argparse.ArgumentParser()
p.add_argument('model',choices=['photos','digits'])
p.add_argument('--label',type=int,default=0)
p.add_argument('--seed',type=int,default=80650391)
p.add_argument('--mode',choices=MODES,default='attention')
p.add_argument('--out',default='sample.png')
args=p.parse_args()
m=load(args.model)
if not 0<=args.label<len(m['mean']):p.error('Label out of range')
x=generate(m,np.array([args.label]),args.seed,args.mode)[0]
Image.fromarray(np.uint8(np.round(x*255))).save(args.out)
