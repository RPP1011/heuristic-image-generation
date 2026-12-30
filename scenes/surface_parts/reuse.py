"""Compare decoded surfaces with the source fragment before any scene transforms."""
from train import Generator, prepare, families, warp_fragment, cv, np, json, Path


def mono(a):
    return cv.cvtColor(a,cv.COLOR_RGB2GRAY).astype('f')


def residual(gray):
    return gray-cv.GaussianBlur(gray,(0,0),2.0)


def main():
    src=Generator()
    out=[]
    for name,ids in sorted(src.groups.items()):
        aux=[]
        groups=families([prepare(src,i) for i in ids],controls=aux)
        for g,(items,flips,axis,split,boundary) in zip(groups,aux):
            for pos,p in enumerate(g['parts']):
                k=p['id']
                j=next(j for j,item in enumerate(items) if item['id']==k)
                photo,mask=warp_fragment(items[j],flips[j],axis,split,pos>=2,boundary)
                truth=mono(photo[:,:,::-1])
                core=cv.erode(mask.astype('uint8'),np.ones((11,11),'uint8')).astype(bool)
                if core.sum()<100 or np.std(residual(truth)[core])<.1:
                    continue
                row=dict(id=k,area=int(core.sum()),name=name)
                fields=np.fromfile(f'raw/{k}.rgb','uint8').reshape(4,256,256,3)
                for mode,a in zip(['coarse','predict','coded','scramble'],fields):
                    render=mono(cv.resize(a,(192,192),interpolation=cv.INTER_LINEAR))
                    x,y=residual(render)[core],residual(truth)[core]
                    corr=float(np.corrcoef(x,y)[0,1]) if np.std(x)>.001 else 0.
                    row[mode]=dict(corr=corr,mae=float(abs(render-truth)[core].mean()),
                                   rms=float(np.sqrt((x*x).mean())))
                out.append(row)
        if len(out)%80==0:
            print(len(out),flush=True)
    Path('reuse.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print('usable',len(out))
    for mode in ('coarse','predict','coded','scramble'):
        print(mode,np.median([[r[mode][m] for m in ['corr','mae','rms']] for r in out],axis=0))


if __name__=='__main__':
    main()
