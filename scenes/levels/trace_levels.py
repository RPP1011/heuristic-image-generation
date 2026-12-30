"""Represent relative lightness with vector level sets. No source colors in the program."""
from pathlib import Path
import base64,json,cv2
import numpy as np

def paths(mask,epsilon,min_area):
    curves,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for c in curves:
        if abs(cv2.contourArea(c))<min_area:continue
        p=cv2.approxPolyDP(c,epsilon,True)
        if len(p)>=3:out.append(p.ravel().tolist())
    return out

def trace(r):
    rgba=cv2.imdecode(np.frombuffer(base64.b64decode(r['texture']),np.uint8),-1)
    mask=rgba[:,:,3]>=128
    Y=(rgba[:,:,:3].astype('f')@np.array([.114,.587,.299],'f'))
    def smooth(a):return cv2.GaussianBlur(a.astype('f'),(7,7),1.1)
    Y=smooth(Y*mask)/np.maximum(.001,smooth(mask))
    cuts=np.quantile(Y[mask],np.arange(1,12)/12)
    levels=[paths(mask,.82,4)]
    for q in cuts:
        levels.append(paths((Y>=q)&mask,1.1,10))
    assert levels[0]
    return dict(id=r['id'],ratio=r['ratio'],grids=r['grids'],variance=r['variance'],
                neighbors=r['neighbors'],levels=levels)

def main():
    shapes=json.loads(Path('shapes.json').read_text())
    compiled={k:[trace(r) for r in views] for k,views in shapes.items()}
    Path('contours.json').write_text(json.dumps(compiled,separators=(',',':'))+'\n')
    sizes=[[sum(len(p)//2 for p in layer) for layer in r['levels']] for rows in compiled.values() for r in rows]
    print('median foreground vertices',np.median(np.sum(sizes,1)),'median outer',np.median(np.array(sizes)[:,0]))
if __name__=='__main__':main()
