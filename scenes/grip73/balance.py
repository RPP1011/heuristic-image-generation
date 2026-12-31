"""Search both limbs and alternative solid anchor pixels at fixed scale."""
import numpy as np,cv2 as cv
from grip import Grip,prop_layer,points,figure
from plan import read,save,sha
from pathlib import Path
from stream import encode
from time import perf_counter
import resource
def optimize(lib,p):
    g=p.get('grip')
    if not g:return
    layers=p['layers'];i=g['actor'];j=g['object']
    r=layers[i]['figure'];q=layers[j]
    _,m,x,y=prop_layer(lib,q)
    v,u=np.where(m>.5);uv=np.column_stack([u+x,v+y])
    sub=uv[::max(1,len(u)//3500)]
    other=np.zeros((1024,1024),'uint8')
    for k,w in enumerate(layers):
        if k==j:continue
        if 'figure' in w:
            color=np.zeros((1024,1024,3),'uint8');figure(color,w['figure'])
            a=(color.max(2)>5)
            other[a]=2 if k==i else 1
        else:
            _,mask,l,t=prop_layer(lib,w)
            a,b=np.where(mask>.5)
            a=a+t;b=b+l;ok=(a>=0)&(a<1024)&(b>=0)&(b<1024)
            other[a[ok],b[ok]]=1
    total=max(1,int((other==2).sum()))
    role=g['role'];tip=points(r)[role]
    center=np.array([q['x'],q['y']])*1024
    def cost(shift):
        a,b=(sub+shift).T
        good=(a>=0)&(a<1024)&(b>=0)&(b<1024)
        cover=other[b[good],a[good]]
        blocked=(cover>0).sum()/len(sub)
        hidden=(cover==2).sum()/len(sub)*len(u)/total
        clipped=1-good.mean()
        loss=4*clipped+2.1*blocked+1.45*hidden+.00020*np.linalg.norm(shift)
        return [round(float(t),6) for t in (loss,clipped,blocked,hidden)]
    start=cost([0,0])
    best=(start[0],g['side'],np.zeros(2,int),start)
    px,py,_=g['decision']['params'][role]
    norm=(uv-uv.min(0))/np.maximum(np.ptp(uv,axis=0),1)-.5
    for side,pt in enumerate(tip):
        for ax in [-.43,-px,0,px,.43]:
            for ay in ([py,-.43,-.32] if role!='hand' else [py,-.25,.25]):
                d=(norm[:,0]-ax)**2+(norm[:,1]-ay)**2
                a=int(d.argmin())
                shift=np.rint(pt-uv[a]).astype(int)
                val=cost(shift)
                penalty=.13*((abs(norm[a,0])-px)**2+(norm[a,1]-py)**2)
                if val[0]+penalty<best[0]:best=(val[0]+penalty,side,shift,val)
    _,side,shift,end=best
    q['x'],q['y']=map(float,(center+shift)/1024)
    p['choice']=dict(side=int(side),move=shift.tolist(),before=start,after=end)
class Balance(Grip):
    def plan(self,text,seed):
        p=super().plan(text,seed)
        optimize(self.lib,p)
        p['method73']='balance'
        return p
def main():
    e=Balance()
    for g in ['natural','fresh']:
        dest=Path('balanced',g,'balance');dest.mkdir(exist_ok=True,parents=True)
        h={};changes={}
        ss=read(g+'_grip')
        for prompt in read('natural' if g=='natural' else 'holdout'):
            for j,seed in enumerate(prompt['seeds']):
                k=f"{prompt['index']:02d}-{j}"
                t=perf_counter()
                p=e.plan(prompt['text'],seed)
                b=encode(e.render(p))
                (dest/(k+'.png')).write_bytes(b)
                h[k]=[sha(b),round(1000*(perf_counter()-t),4)]
                if 'choice' in p:changes[k]=p['choice']
                old=ss[k]
                assert seed==old['seed']
                for i,(q,u) in enumerate(zip(p['layers'],old['layers'])):
                    if 'figure' in q:assert q['figure']==u['figure']
                    else:assert q['alpha71']==u['alpha'] and q['fusion']==u['fusion']
                    if i!=p.get('grip',{}).get('object'):
                        assert all(q[t]==u[t] for t in ('x','y','extent'))
                if k not in changes or changes[k]['move']==[0,0]:assert h[k][0]==old['sha']
        save('balanced/'+g+'_hashes',dict(balance=h))
        save('balanced/'+g+'_changes',changes)
        print(g,len(changes),flush=True)
if __name__=='__main__':main()
