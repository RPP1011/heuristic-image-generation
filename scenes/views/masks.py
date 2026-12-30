"""Classify COCO validation masks by the nearest view, without colors or annotations at inference."""
from pathlib import Path
import sys,json,base64
import numpy as np
import cv2
sys.path[:0]=['../forms','..']
from fit import read,raster
cv2.setNumThreads(1)

def decode(r):
    tile=cv2.imdecode(np.frombuffer(base64.b64decode(r['alpha']),np.uint8),-1)
    return (cv2.resize(tile[:,:,3],(24,24),interpolation=cv2.INTER_AREA)>=128).astype('f')

def main():
    views=json.loads(Path('views.json').read_text())
    bank=json.loads(Path('outlines.json').read_text())
    val=read('val')
    names=sorted(bank)
    rows=[(k,r) for k,name in enumerate(names) for r in val[name]]
    X=np.stack([raster(r,24) for k,r in rows]).astype('f').reshape(len(rows),-1)
    aspect=np.log(np.array([r['bbox'][2]/r['bbox'][3] for k,r in rows],'f'))
    truth=np.array([k for k,r in rows])
    results={}
    predictions=[dict(id=r['id'],image=r['image_id'],name=names[k]) for k,r in rows]
    for mode in ['legacy','typical','contrast']:
        examples=[v for name in names for v in (bank[name] if mode=='legacy' else
            [views['bank'][s['key']] for s in views['catalog'][name][mode]])]
        Y=np.stack([decode(v) for v in examples])
        R=np.log(np.array([v['ratio'] for v in examples],'f'))
        same=np.maximum(X@Y.reshape(len(Y),-1).T,X@Y[:,:,::-1].reshape(len(Y),-1).T)
        d=(X.sum(1)[:,None]+Y.sum((1,2))-2*same)/576+.105*np.abs(aspect[:,None]-R)
        cost=d.reshape(len(X),len(names),3).min(2)
        pred=cost.argmin(1)
        for r,y in zip(predictions,pred):r[mode]=names[y]
        per={n:dict(hit=int(((pred==k)&(truth==k)).sum()),count=int((truth==k).sum())) for k,n in enumerate(names)}
        results[mode]=dict(n=len(rows),hit=int((truth==pred).sum()),accuracy=float((truth==pred).mean()),
            macro=float(np.mean([v['hit']/v['count'] for v in per.values() if v['count']])),
            categories=sum(v['count']>0 for v in per.values()),by_class=per)
        print(mode,{k:v for k,v in results[mode].items() if k!='by_class'})
    Path('mask_report.json').write_text(json.dumps(results,indent=2)+'\n')
    Path('mask_predictions.json').write_text(json.dumps(predictions,separators=(',',':'))+'\n')
if __name__=='__main__':main()
