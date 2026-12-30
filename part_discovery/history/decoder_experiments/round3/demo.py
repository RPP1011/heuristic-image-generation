"""Use fitted weights with a new local image. Outputs reconstructed frames and missing crops."""
from round3.shared import encode,prequant,cv2,np,Path
from round3.expand.run import decode,ROOT
from round3.evaluate import harmonic
from round3.appearance.run import predict as appearance
from round3.structure.run import predict as structure
from round3.expand.run import predict as expanded
import argparse
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image')
    p.add_argument('out',type=Path)
    for dim in ('x','y'):p.add_argument('--'+dim,type=int,default=66,choices=range(36,97,3))
    args=p.parse_args()
    raw=cv2.imread(args.image,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if raw is None:p.error('Cannot open input image')
    src=cv2.resize(raw,(192,192),interpolation=cv2.INTER_AREA)[:,:,::-1].astype('f')
    args.out.mkdir(parents=True,exist_ok=True)
    def save(name,img):
        if not cv2.imwrite(str(args.out/(name+'.png')),img[:,:,::-1]):raise IOError(name)
    y,x=args.y,args.x
    case=encode(src,y,x)
    save('masked_input_192',case['rgb'].astype('uint8'))
    for name,fn in [('structure',structure),('appearance',appearance),('expanded',expanded),('harmonic',harmonic)]:
        save('crop_'+name,fn(case,y,x))
    reference=cv2.resize(src.astype('uint8'),(168,168),interpolation=cv2.INTER_AREA)
    save('reference',reference)
    save('crop_truth',reference[y:y+36,x:x+36])
    with np.load(ROOT/'full_weights.npz') as f:decoded=decode(src,prequant(src,168),dict(f))
    for name,img in decoded.items():save('full_'+name,img)
if __name__=='__main__':main()
