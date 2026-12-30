from engine import *
from PIL import Image
import argparse,json

def generate(folder,out,seed,count,temp,label,stage,scale,baseline):
    state=json.loads((folder/'history.json').read_text())
    bank=read(folder/'bank.npz')
    rows=[]
    for c in range(6) if label is None else [label]:
        m=read(folder/(f'c{c}_r0000.npz' if baseline else state['active'][str(c)]))
        if stage=='smooth': m["params"][0]=0
        x=sample(m,bank,count,seed+100*c,temp,{'coarse':0,'mid':1}.get(stage,2))
        rows.append(np.concatenate(pixels(x),axis=1))
    im=Image.fromarray(np.concatenate(rows,axis=0))
    im.resize((im.width*scale,im.height*scale),Image.Resampling.NEAREST).save(out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=Path('run'))
    p.add_argument('--out',default='grid.png')
    p.add_argument('--seed',type=int,default=123)
    p.add_argument('--count',type=int,default=8,choices=range(1,65))
    p.add_argument('--temp',type=float,default=1.)
    p.add_argument('--label',type=int,choices=range(6))
    p.add_argument('--stage',choices=['coarse','mid','full','smooth'],default='full')
    p.add_argument('--scale',type=int,default=2)
    p.add_argument('--baseline',action='store_true')
    generate(**vars(p.parse_args()))
