"""Reconstruct every primary winning score from frozen ID votes. Optionally explain a new JPEG."""
from run import HERE, MODEL, OUTPUT, np, argparse, json, fast, normalize, view, point, S
from relations import OFF, read
from audit_peaks import explain
from pathlib import Path

def trace(img,st,w):
    import encode_cpu as cpu
    a=cpu.cv2.imread(str(img),cpu.cv2.IMREAD_COLOR|cpu.cv2.IMREAD_IGNORE_ORIENTATION)
    if a is None: raise ValueError(f'No image at {img}')
    a=cpu.cv2.resize(a,(192,192),interpolation=cpu.cv2.INTER_AREA)[:,:,::-1].astype('f')
    grids=[]
    for s in S:
        patch=cpu.words(a,s)
        composite,_=cpu.composite(patch)
        grids.append(np.stack((patch[2:-2,2:-2].ravel(),composite.ravel()),1))
    x=np.concatenate(grids)
    blocks=normalize(fast(x[None],st),st)
    xy=point((view(blocks,'ordered')@w['ridge_ordered'])[0])
    e=explain(x,xy,st,w)
    return dict(peak=xy,offsets_yx=OFF,**e)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo',nargs='?')
    args=parser.parse_args()
    st=dict(np.load('learned.npz'))
    w={'ridge_ordered':np.load(MODEL)['primary']}
    if args.photo:
        print(json.dumps(trace(args.photo,st,w),indent=2))
    else:
        predictions=json.loads(OUTPUT.read_text())
        errors=[explain(read(int(i)),v['primary'],st,w)['error'] for i,v in predictions.items()]
        print('Peaks reconstructed',len(errors),'maximum absolute error',max(errors))
