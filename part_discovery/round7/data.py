"""Prepare previous training members. Regenerate the original registration from saved indices."""
from round6.shared import *
from round5.synthesize import align,standard
from scipy.fft import idctn
D=Path('round7')
def patches(split,ix):
    out=[]
    for j,x,y,s in boxes(split)[ix]:
        a=photo(split,int(j));b=cv2.copyMakeBorder(a,36,36,36,36,cv2.BORDER_REFLECT_101)
        r=s//2
        p=b[y+36-r:y+36+r,x+36-r:x+36+r]
        out.append(cv2.resize(p,(40,40),interpolation=cv2.INTER_AREA if s>40 else cv2.INTER_CUBIC))
    return np.stack(out)
def context(split,ix,tr):
    out=[]
    for (j,x,y,s),(side,dy,dx) in zip(boxes(split)[ix],tr):
        a=photo(split,int(j));f=s/side
        m=np.array([[f,0,x-.5+(dx-39.5)*f],[0,f,y-.5+(dy-39.5)*f]],'f')
        out.append(cv2.warpAffine(a,m,(80,80),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101))
    return np.stack(out)
def training():
    wide=np.load('round5/context/wide.npz')
    members=wide['members'];ix=np.concatenate([a[a>=0] for a in members])
    y=np.repeat(np.arange(3),(members>=0).sum(1))
    _,tr=align(patches('train',ix).astype('f'))
    a=context('train',ix,tr)
    z=standard(a)
    proto=idctn(wide['weights'][:,0].reshape(3,44,44),s=(80,80),axes=(1,2),norm='ortho')
    from scipy.fft import dctn
    for c in range(3):
        ref=dctn(z[y==c].mean(0),norm='ortho')[:44,:44]
        print('group',c+1,'max coefficient error',np.abs(ref.ravel()-wide['weights'][c,0]).max())
        assert np.allclose(ref.ravel(),wide['weights'][c,0],atol=.0001)
    return a[y>0],y[y>0]-1,proto[1:],ix[y>0]
def testing():
    # Only for an external masked-region test. No alignment from the hidden pixels.
    ids,score=assignments('cars');iou=np.load(F/'cars_iou.npy');b=boxes('cars')
    eligible=np.flatnonzero((ids==104)&(iou>=.2))
    top=eligible[np.argsort(-score[eligible],kind='stable')]
    ix=top[np.sort(np.unique(b[top,0],return_index=True)[1])]
    x=context('cars',ix,np.tile([40,0,0],(len(ix),1)))
    return x,ix
if __name__=='__main__':
    a,y,p,ix=training();print(a.shape,y.shape)
