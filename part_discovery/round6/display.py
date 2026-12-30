"""Export the fitted fields for live sampling and exact replay galleries."""
from round6.parents import *
from round6.blind import hide
from base64 import b64encode
import sys
def image(a):
    return 'data:image/png;base64,'+b64encode(cv2.imencode('.png',a)[1]).decode()
def basis(w):
    w=w.astype('d')
    a=idctn(w[:,:68*104].reshape(7,68,104),s=(H,W),axes=(1,2),norm='ortho')
    f=idctn(w[:,68*104:].reshape(7,14,22,2),s=(H,W),axes=(1,2),norm='ortho')/6
    u=np.stack([a,f[...,0],f[...,1]],axis=1)
    scale=np.max(np.abs(u),axis=(2,3))/32766
    q=np.rint(u/scale[:,:,None,None]).astype('<i2')
    return [b64encode(q.tobytes()).decode(),scale.ravel().tolist()]
def main():
    root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
    root.mkdir(exist_ok=True,parents=True)
    (R/'work').mkdir(exist_ok=True)
    rows=[];states={}
    for key in ('recur0','reciprocal0','relations0','appearance0','consensus0'):
        f=np.load(R/'models'/(key+'.npz'))
        for control in (False,True):
            a=f['random' if control else 'images']
            states[key+str(int(control))]=dict(basis=basis(f['control' if control else 'fit']),
               photos=image(np.vstack([np.hstack(a[i:i+4]) for i in range(0,16,4)])),
               masked=image(np.hstack([hide(g) for g in a[:4]])),
               start=(.55*np.random.default_rng(int(f['seed'])).normal(size=6)).tolist())
        if key in ('relations0','reciprocal0','recur0'):rows.append([image(g) for g in f['images'][:4]])
        if key=='recur0':rows.append([image(hide(g)) for g in f['images'][:4]])
        if key=='relations0':rows.append([image(g) for g in f['random'][:4]])
    (R/'work/chart.json').write_text(json.dumps(rows))
    page=(R/'lab.template').read_text().replace('DATA_HERE',json.dumps(states,separators=(',',':')))
    (root/'vehicle_lab.html').write_text(page)
if __name__=='__main__':main()
