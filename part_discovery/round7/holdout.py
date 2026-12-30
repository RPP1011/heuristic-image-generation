"""Repeat the locked controls on 64 new latent draws and compare with a simple output warp."""
from round7.measure import *
from round7.context import vote
def main():
    seed=902341
    z=.55*np.random.default_rng(seed).normal(size=(64,6));s=load()
    src=np.stack([edit(s,q)[0] for q in z])
    report={'seed':seed,'n':len(z)};arrays={'z':z,'src':src}
    for key in ['spacing','size','feedback','combined']:
        kw=cases[key];rows=[edit(s,q,**kw) for q in z]
        pics=np.stack([r[0] for r in rows])
        ty=np.array([r[1:] for r in rows]) if 'mode' in kw else None
        row,r=check(s,src,pics,key,'fresh',ty)
        if ty is not None:
            x=np.stack([square(a.astype('f'),anchors[0],s['width']) for a in src])
            baseline=vote(s,x)>0
            target=ty[:,1]
            row['classifier_before_target_match']=int((baseline==target).sum())
            row['target_counts']=np.bincount(target,minlength=2).tolist()
            t=kw.get('separation',1)
            c=((anchors[0]-[P,Q])*t)+[P,Q]
            newx=np.stack([square(a.astype('f'),c,s['width']*kw.get('scale',1)) for a in pics])
            row['classifier_flipped_to_target']=int(((baseline!=target)&((vote(s,newx)>0)==target)).sum())
        row['mae_outer_rows']=float(np.abs(src[:,:16].astype(float)-pics[:,:16]).mean())
        row['mae_left']=float(abs(src[:,44:68,28:52].astype(float)-pics[:,44:68,28:52]).mean())
        row['mae_right']=float(abs(src[:,44:68,124:148].astype(float)-pics[:,44:68,124:148]).mean())
        report[key]=row
        arrays[key]=pics
        if key in ['spacing','size']:
            _,uv=frame(s,kw.get('separation',1),kw.get('scale',1))
            warp=np.stack([remap(a,uv) for a in src])
            report[key+'_warp'],_=check(s,src,warp,key,'output_warp')
            arrays[key+'_warp']=warp
    (D/'fresh.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(D/'fresh.npz',**arrays)
if __name__=='__main__':main()
