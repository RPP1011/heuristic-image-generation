"""Read edits back from the rendered images. The registration sees source, result, and original anchors only."""
import json
from round7.editor import *
from round7.context import vote
from scipy.ndimage import map_coordinates,spline_filter
from scipy.optimize import least_squares
from scipy.stats import pearsonr
def register(a,b,c):
    # Find feature in a 60px-wide strip, coarse-to-fine. Fit translation and isotropic scale.
    patch=cv2.getRectSubPix(a,(24,24),tuple(c))
    x0=int(c[0])-30;y0=int(c[1])-22
    search=b[y0:y0+45,x0:x0+61]
    init=(0.,0.,1.)
    best=-np.inf
    for width in [20,24,28,32]:
        t=cv2.resize(patch,(width,width),interpolation=cv2.INTER_CUBIC)
        _,v,_,(u,w)=cv2.minMaxLoc(cv2.matchTemplate(search,t,cv2.TM_CCOEFF_NORMED))
        if v>best:
            init=(x0+u+(width-1)/2,y0+w+(width-1)/2,width/24);best=v
    gy,gx=np.mgrid[-10:11,-10:11]
    def obs(arr,cx,cy,m):
        v=map_coordinates(arr,[cy+gy*m,cx+gx*m],order=3,prefilter=False).ravel()
        v-=v.mean()
        return v/np.linalg.norm(v)
    src=obs(spline_filter(a),*c,1.)
    target=spline_filter(b)
    def err(q):return obs(target,*q)-src
    res=least_squares(err,init,bounds=([c[0]-22,c[1]-13,.7],[c[0]+22,c[1]+13,1.4]),max_nfev=30)
    return *res.x,1-res.cost
def basis(s):
    w=s['fit'].astype('d')
    a=idctn(w[:,:68*104].reshape(7,68,104),s=(H,W),axes=(1,2),norm='ortho')
    f=idctn(w[:,68*104:].reshape(7,14,22,2),s=(H,W),axes=(1,2),norm='ortho')/6
    return a,f
def optimize(B,z,source,target):
    # Let the six-input model see the full edited target. Emphasize both part regions.
    r=np.maximum(abs(abs(X-P)-L/2),abs(Y-Q))
    select=(r<23)|((X%4==0)&(Y%4==0))
    a,flow=B
    f=flow[:,select,:]
    ref=target[select].astype('d')
    weights=np.where(r[select]<23,1.,.6)
    xy=grid[select].astype('d')
    def fun(t):
        v=np.r_[1,t];im=np.einsum('i,ijk->jk',v,a);uv=xy-np.einsum('i,ijk->jk',v,f)
        output=map_coordinates(im,[uv[:,1],uv[:,0]],mode='mirror',order=1)
        return np.r_[(output-ref)*weights,32*(t-z)]
    results=[least_squares(fun,start,bounds=(-2.5,2.5),max_nfev=25) for start in [z,np.zeros(6)]]
    win=min(results,key=lambda q:q.cost)
    v=np.r_[1,win.x]
    return raster(decode(np.einsum('i,ijk->jk',v,a).astype('f'),np.einsum('i,ijkl->jkl',v,flow).astype('f'))),win.x
def check(s,src,gen,key,kind,types=None):
    delta=abs(src.astype('f')-gen)
    d=np.maximum(abs(abs(X-P)-L/2),abs(Y-Q))
    far=d>=32;other=np.maximum(abs(X-anchors[1,0]),abs(Y-Q))<=11.5
    stats={'far_mae':float(delta[:,far].mean()),'changed_fraction':float((delta>0).mean()),'opposite_max':float(delta[:,other].max()),'whole_mae':float(delta.mean())}
    regs=np.array([[register(a,b,c) for c in anchors] for a,b in zip(src,gen)])
    sep=np.linalg.norm(regs[:,1,:2]-regs[:,0,:2],axis=1)/L
    scales=regs[:,:,2];cor=regs[:,:,3]
    for label,arr in [('spacing',sep),('scale',scales),('correlation',cor)]:
        stats[label]=dict(median=float(np.median(arr)),p10=float(np.quantile(arr,.1)),p90=float(np.quantile(arr,.9)))
    kw=cases[key]
    good=(abs(sep-kw.get('separation',1))<.02)&(abs(scales-kw.get('scale',1))<.035).all(1)&(cor>.8).all(1)
    stats['joint_pass']=int(good.sum())
    if types is not None:
        group=kw.get('group','old')
        c=((anchors[0]-[P,Q])*kw.get('separation',1))+[P,Q]
        obs=np.stack([square(a.astype('f'),c,s['width']*kw.get('scale',1)) for a in gen])
        q=classify(s,obs,group)
        stats['prototype_matches']=int(((q>0)==types[:,1]).sum())
        stats['mean_target_margin']=float((q*(2*types[:,1]-1)).mean())
        if group=='old':
            stats['classifier_matches']=int(((vote(s,obs)>0)==types[:,1]).sum())
    print(key,kind,*(round(stats[k]['median'],4) for k in ('spacing','scale','correlation')),stats['joint_pass'],round(stats['far_mae'],3),stats.get('prototype_matches'),stats.get('classifier_matches'),flush=True)
    return stats,regs
def main():
    s=load()
    out=dict(np.load(D/'draws.npz'))
    B=basis(s);src=out['original'];reports={};measured={};baseline={}
    for key,kw in cases.items():
        reports[key]={}
        for kind in ['full','raw','six']:
            if kind=='six' and key not in ['spacing','size','swap','joint','feedback','combined']:continue
            if kind=='six':
                a,z=zip(*(optimize(B,q,b,v) for q,b,v in zip(out['z'],src,out[key])))
                pic=np.stack(a);baseline[key]=pic;baseline[key+'_z']=np.stack(z)
            else:pic=out[key+('_raw' if kind=='raw' else '')]
            reports[key][kind],measured[key+'_'+kind]=check(s,src,pic,key,kind,out.get(key+'_types'))
    for k in ['swap','interior','feedback','inner_feedback','combined']:
        group=cases[k].get('group','old')
        a=np.stack([square(x.astype('f'),anchors[0],s['width']) for x in src])
        before=classify(s,a,group)
        types=out[k+'_types']
        reports[k]['start_matches']=int(((before>0)==types[:,0]).sum())
        reports[k]['target_counts']=np.bincount(types[:,1],minlength=2).tolist()
    np.savez_compressed(D/'six.npz',**baseline)
    np.savez_compressed(D/'registrations.npz',**measured)
    (D/'metrics.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main()
