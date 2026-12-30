"""CLI for the generic code, independent test sampling and source-free decode."""
import argparse
from round8.transform import *
from round8.prior import synth,iid
def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['encode','decode','draw','complete'])
    p.add_argument('--input');p.add_argument('--output',required=True)
    p.add_argument('--budget',type=int,default=4096,help='maximum payload in units of 4 bytes')
    p.add_argument('--dense',action='store_true')
    p.add_argument('--independent',action='store_true')
    p.add_argument('--seed',type=int,default=8079)
    a=p.parse_args()
    s=dict(np.load(D/'state.npz'))
    if a.action in ['encode','complete']:
        im=cv2.imread(a.input)
        if im is None:raise FileNotFoundError(a.input)
        x=cv2.resize(im,(H,H),interpolation=cv2.INTER_AREA)[None,:,:,::-1]
    if a.action=='encode':
        if not 2<=a.budget<=M:p.error('Budget must be between 2 and 49152')
        i,v=encode(x,s,'tree',a.budget if a.dense else a.budget*4//6,sparse=not a.dense)
        np.savez(a.output,values=v,indices=i if i is not None else np.empty(0,'uint16'))
        print('Code payload bytes',v.nbytes+(0 if i is None else i.nbytes));return
    if a.action=='decode':
        f=np.load(a.input,allow_pickle=False)
        i=f['indices'];v=f['values']
        pic=out(decode((i if i.size else None,v),s,'tree'))[0]
    if a.action=='draw':
        gen=iid(s,16,a.seed) if a.independent else synth(s,dict(np.load(D/'prior.npz')),16,a.seed)
        pic=grid(gen,4)
    if a.action=='complete':
        code=forward(x,s);code[:,256:]=0
        pic=synth(s,dict(np.load(D/'prior.npz')),1,a.seed,noise=0,given=code)[0]
    save(a.output,pic)
if __name__=='__main__':main()
