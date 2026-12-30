"""Only traces of image edges and sampled annotations go into the offline viewer."""
from dataset import *
import cv2
cv2.setNumThreads(1)
def main():
    g=load('groups');masks=load('targets')
    ids=sum([g[k] for k in ['cars','bikes','reserve']],[])
    edges=[];overlays=[]
    n=168;y,x=np.mgrid[:n,:n]
    pts=(np.stack([x.ravel(),y.ravel()],1)+.5)/n
    for i in ids:
        img=cv2.imread(f'photos/{i}.jpg',cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
        gray=cv2.resize(img,(n,n),interpolation=cv2.INTER_AREA)
        edges.append(np.packbits(cv2.Canny(cv2.GaussianBlur(gray,(3,3),.7),38,83)>0))
        overlays.append(np.packbits(check(target(i,masks),pts)))
    np.savez_compressed('sketch.npz',ids=ids,edges=edges,masks=overlays)
if __name__=='__main__':main()
