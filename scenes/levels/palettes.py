"""Fit class tone curves on photos disjoint from all contour sources."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json,random,hashlib
sys.path[:0]=['../forms','..']
from fit import read,download,ROOT
import numpy as np
import cv2
cv2.setNumThreads(1)

def encode(r):
    if not download(r):return None
    file=ROOT/r['im']['file_name']
    image=cv2.imread(str(file))
    mask=np.zeros(image.shape[:2],np.uint8)
    for s in r['segmentation']:
        cv2.fillPoly(mask,[np.round(np.array(s).reshape(-1,2)).astype('i')],1)
    mask=cv2.erode(mask,np.ones((3,3),np.uint8))
    if mask.sum()<400:return None
    colors=image[mask>0,::-1].astype('f')
    idx=np.argsort(colors@np.array([.299,.587,.114],'f'))
    # Twelve equal-population bands. No location or pixel sample survives.
    tones=[colors[a].mean(0).round(2).tolist() for a in np.array_split(idx,12)]
    return dict(id=r['id'],image=r['image_id'],license=r['im']['license'],
                source=r['im']['flickr_url'],sha256=hashlib.sha256(file.read_bytes()).hexdigest(),tones=tones)

def main():
    excluded={x['image_id'] for x in json.loads(Path('sources.json').read_text()).values()}
    data=read('train')
    rng=random.Random(576)
    out={}
    with ThreadPoolExecutor(10) as pool:
        for name in sorted(data):
            rows=sorted(data[name],key=lambda r:r['id'])
            rng.shuffle(rows)
            choices=[]
            seen=set()
            for r in rows:
                if r['im']['license'] not in (4,5) or r['image_id'] in excluded|seen:continue
                if r['area']<4500 or r['touch']>1:continue
                choices.append(r)
                seen.add(r['image_id'])
                if len(choices)==16:break
            examples=[v for v in pool.map(encode,choices) if v]
            print(name,len(examples),flush=True)
            assert len(examples)>=3
            out[name]=examples
            Path('donors.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    assert not excluded & {r['image'] for rows in out.values() for r in rows}
    print('finished',sum(map(len,out.values())))

if __name__=='__main__':main()
