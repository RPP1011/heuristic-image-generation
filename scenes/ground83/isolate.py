"""External evaluation of cross-object contamination in training crops, excluded from generation."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
def read(f):return json.loads(Path(f+'.json').read_text())
def save(f,v):Path(f+'.json').write_text(json.dumps(v,sort_keys=True,separators=(',',':'))+'\n')
def render():
    from consensus_fit import examples
    from parts import Bank
    from alloy import paths,raw
    from mend import restore
    from ground import rate
    from stream import encode
    import cv2 as cv
    bank=Bank();db=examples(bank);jobs={}
    dest=Path('alone');dest.mkdir(exist_ok=True)
    for k,entry in read('ownership').items():
        kind,i,r=db[int(k)]
        complete=rate(kind)>=.5
        if not complete and entry['inside']<.045:continue
        a=raw(bank,int(k));m=paths(bank.get(int(k))['outline'])>0
        b,n=restore(a,m,dict(entry,complete=complete),int(k))
        guests=sorted(set(x for x,_ in entry['labels'] if x!=kind))
        for j,(img,mask) in enumerate([(a,m),(b,n)]):
            w=round(660*min(1,r));h=round(660*min(1,1/r))
            px=np.full((1024,1024,3),192,np.uint8)
            alpha=cv.resize(mask.astype('f'),(w,h))[:,:,None]
            y,x=(1024-h)//2,(1024-w)//2
            px[y:y+h,x:x+w]=np.clip(cv.resize(img,(w,h))*alpha+192*(1-alpha),0,255).astype('uint8')
            buf=encode(px)
            name=k+'-'+str(j)
            (dest/(name+'.png')).write_bytes(buf)
            jobs[name]=dict(kind=kind,photo=i,guests=guests,sha=hashlib.sha256(buf).hexdigest())
    save('isolated_inputs',jobs);print(len(jobs),'images')
def detect():
    import torch
    from PIL import Image
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
    w=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model=fasterrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
    prep=w.transforms();jobs=read('isolated_inputs');keys=sorted(jobs)
    with torch.inference_mode():
        for start in range(0,len(keys),4):
            group=keys[start:start+4];imgs=[]
            for k in group:
                p=Path('alone',k+'.png')
                assert hashlib.sha256(p.read_bytes()).hexdigest()==jobs[k]['sha']
                with Image.open(p) as im:imgs.append(prep(im.convert('RGB')).cuda())
            for k,r in zip(group,model(imgs)):
                q=jobs[k]
                q['conf']={t:round(max(r['scores'][r['labels']==w.meta['categories'].index(t)].tolist()+[0]),6) for t in q['guests']+[q['kind']]}
            if start%128==0:print(start,len(keys),flush=True)
    save('isolated_scores',jobs)
def report():
    from report import interval
    jobs=read('isolated_scores')
    a=[];b=[];grp=[];lookup={}
    for key,r in jobs.items():
        if not key.endswith('-0'):continue
        s=jobs[key[:-1]+'1']
        for q,v in [(r,a),(s,b)]:
            target=q['conf'][q['kind']]>=.5
            other=any(q['conf'][c]>=.5 for c in q['guests'])
            v.append([target,other,target and not other])
        grp.append(lookup.setdefault(r['photo'],len(lookup)))
    a=np.array(a,int);b=np.array(b,int)
    out=dict(n=len(a),photos=len(lookup))
    for j,k in enumerate(['target','other','clean']):
        out[k]=dict(before=int(a[:,j].sum()),after=int(b[:,j].sum()),delta=interval(b[:,j]-a[:,j],grp))
    print(out);save('isolated',out)
if __name__=='__main__':dict(render=render,detect=detect,report=report)[sys.argv[1]]()
