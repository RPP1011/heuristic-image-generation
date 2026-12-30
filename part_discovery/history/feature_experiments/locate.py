"""Use a saved readout on one uncropped image. No PACO data or GPU required."""
from hough import *
from consensus import combine
from audit_peaks import explain
import encode_cpu as cpu
import argparse
def locate(path):
    st=dict(np.load('learned.npz'));w=dict(np.load('readout.npz'));ht=dict(np.load('hough.npz'))
    img=cpu.cv2.imread(str(path),cpu.cv2.IMREAD_COLOR|cpu.cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:raise ValueError("Could not read the input image")
    img=cpu.cv2.resize(img,(192,192),interpolation=cpu.cv2.INTER_AREA)[:,:,::-1].astype('f')
    grids=[];previous=[]
    for s in S:
        a=cpu.words(img,s)
        b,old=cpu.composite(a)
        grids.append(np.stack([a[2:-2,2:-2].ravel(),b.ravel()],1))
        previous.append(old.ravel().astype('e'))
    X=np.concatenate(grids)[None]
    v=trace_scores(normalize(fast(X,st),st),w);v.update(scores(X,ht))
    result={k:point(a[0]) for k,a in v.items()}
    result.update({'multi'+k:point(combine(a)[0]) for k,a in v.items()})
    result['former']=point(np.concatenate(previous))
    return {'predictions':result,'ridge_ordered_trace':explain(X[0],result['ridge_ordered'],st,w),'offsets_yx':OFF}
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo')
    a=parser.parse_args()
    print(json.dumps(locate(a.photo),indent=2))
