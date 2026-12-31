"""Audit rendered prop masks, overlap with the arm, and the visible change in paired PNGs."""
from attach import Attach,prop_layer,figure
from plan import read,save,sha
from pathlib import Path
import cv2 as cv,numpy as np

def audit(m):
    logs=read('focus_'+m)
    model=Attach(m)
    details={}
    def load(k):
        b=Path('focus',m,k+'.png').read_bytes()
        assert sha(b)==logs[k]['sha']
        return cv.imdecode(np.frombuffer(b,np.uint8),cv.IMREAD_COLOR)
    for v in read('focus'):
        for j,seed in enumerate(v['seeds']):
            i=v['index'];k=f'{i:02d}-{j}'
            p=model.plan(v['text'],seed)
            op=p['attachment']
            assert op==logs[k]['op']
            r=p['layers'][0]['figure']
            im,mask,l,t=prop_layer(model.lib,p['layers'][1])
            assert sha(im.tobytes()+mask.tobytes())==op['digest']
            y,x=np.where(mask>.5);x+=l;y+=t
            assert min(y.min(),x.min())>=0 and max(y.max(),x.max())<1024
            a=np.zeros((1024,1024,3),np.uint8)
            figure(a,r,op['arm'])
            covered=np.any(a[y,x]!=0,axis=-1)
            q=details[k]=dict(request=op['requested'],relation=op['relation'],n=int(x.size),
                visible=int((~covered).sum() if op['relation']=='hand' else x.size),
                wrist=op['wrist_gap'],head=op['head_gap'])
            if i%2==0:
                changed=np.any(load(k)!=load(f'{i+1:02d}-{j}'),axis=2)
                q['change']=round(float(changed.mean()),6)
    rows=list(details.values())
    hands=[q for q in rows if q['request']=='hand']
    heads=[q for q in rows if q['request']=='head']
    def stats(x):return np.percentile(x,[0,50,100]).round(5).tolist()
    return dict(held_within_2px=sum(q['wrist']<=2 for q in hands),
        held_gap=stats([q['wrist'] for q in hands]),worn_gap=stats([q['head'] for q in heads]),
        held_visible=stats([q['visible']/q['n'] for q in hands]),
        held_pixels=stats([q['visible'] for q in hands]),
        change=stats([q['change'] for q in rows if 'change' in q]),rows=details)
if __name__=='__main__':save('contact_results',{m:audit(m) for m in ('neutral','anchor','attach')})
