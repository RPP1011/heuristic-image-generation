"""External source check after locking the generator. Never imported by scene code."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

def read(name):return json.loads(Path(name+'.json').read_text())
def save(name,v):Path(name+'.json').write_text(json.dumps(v,separators=(',',':'),sort_keys=True)+'\n')
def render():
    from consensus_fit import examples
    from parts import Bank
    from alloy import raw,paths
    import cv2 as cv
    lib=Bank()
    out=Path('singles');out.mkdir(exist_ok=True)
    rows={}
    for key,(kind,i,ratio) in sorted(examples(lib).items()):
        data=raw(lib,key)
        mask=paths(lib.get(key)['outline']).astype('f')
        width=round(660*min(1,ratio));height=round(660*min(1,1/ratio))
        pic=cv.resize(np.clip(data,0,255).astype('uint8'),(width,height))
        matte=cv.resize(mask,(width,height))[:,:,None]
        px=np.full((1024,1024,3),192,'uint8')
        x=(1024-width)//2;y=(1024-height)//2
        px[y:y+height,x:x+width]=np.clip(matte*pic+(1-matte)*192,0,255).astype('uint8')
        f=out/(str(key)+'.png');cv.imwrite(str(f),px,[cv.IMWRITE_PNG_COMPRESSION,1])
        rows[str(key)]=[kind,hashlib.sha256(f.read_bytes()).hexdigest()]
    save('source_inputs',rows)
def detect():
    import torch
    from PIL import Image
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
    w=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    net=fasterrcnn_resnet50_fpn_v2(weights=w).eval().cuda();prep=w.transforms()
    jobs=read('source_inputs')
    keys=sorted(jobs)
    with torch.inference_mode():
        for start in range(0,len(keys),4):
            batch=keys[start:start+4];images=[]
            for k in batch:
                path=Path('singles',k+'.png')
                assert hashlib.sha256(path.read_bytes()).hexdigest()==jobs[k][1]
                with Image.open(path) as im:images.append(prep(im.convert('RGB')).cuda())
            for k,o in zip(batch,net(images)):
                target=w.meta['categories'].index(jobs[k][0])
                value=max(o['scores'][o['labels']==target].tolist()+[0.])
                jobs[k].append(round(value,7))
            if start%200==0:print(start,len(keys),flush=True)
    save('source_scores',jobs)
def report():
    rows=read('source_scores')
    scores=read('support')
    assert rows.keys()==scores.keys()
    by={}
    for cls in sorted({v[0] for v in rows.values()}):
        values=sorted((scores[k]['percentile'],v[2]) for k,v in rows.items() if v[0]==cls)
        count=max(1,len(values)//4)
        a=np.array(values)
        by[cls]=dict(n=len(a),quartile=count,low=int((a[:count,1]>=.5).sum()),high=int((a[-count:,1]>=.5).sum()))
    diffs=np.array([(v['high']-v['low'])/v['quartile'] for v in by.values()])
    ix=np.random.default_rng(8291).integers(len(by),size=(10000,len(by)))
    stats=dict(n=len(rows),classes=len(by),correct=sum(r[2]>=.5 for r in rows.values()),
        delta=np.round([diffs.mean(),*np.percentile(diffs[ix].mean(1),[2.5,97.5])],6).tolist(),
        **{f:sum(r[f] for r in by.values()) for f in ('low','high','quartile')})
    print(stats);save('source',dict(overall=stats,classes=by))
if __name__=='__main__':dict(render=render,detect=detect,report=report)[sys.argv[1]]()
