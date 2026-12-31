"""Diagnostic only. Remove selected layers without replanning, reflow or changing the seed."""
from stages import read,save
from pathlib import Path
import sys,hashlib

def render():
    from consensus import engine
    from stream import encode
    import numpy as np
    import cv2 as cv
    method=sys.argv[2]
    worker=int(sys.argv[3])
    e=engine(method)
    out=Path('omitted');out.mkdir(exist_ok=True)
    jobs=[]
    prompts=read('natural')
    cache={}
    for j,r in enumerate(read('stage_scores')):
        if r['method']!=method or j%3!=worker:continue
        k=r['key'];c=r['kind']
        if k not in cache:
            q=prompts[int(k[:2])]
            p=e.plan(q['text'],q['seeds'][int(k[-1])])
            assert hashlib.sha256(encode(e.render(p))).hexdigest()==read('natural_hashes')[method][k][0]
            cache[k]=p
        p=cache[k]
        targets=[i for i,l in enumerate(p['layers']) if l['kind']==c]
        t=max(targets,key=lambda i:p['layers'][i]['extent'])
        assert p['layers'][t]['donors']==r['donors'] and len(targets)==r['count']
        f,h=r['images']['placed']
        data=Path('stages',f).read_bytes()
        assert hashlib.sha256(data).hexdigest()==h
        mask=cv.imdecode(np.frombuffer(data,np.uint8),1)
        y,x=np.where(np.any(mask!=192,axis=2))
        bounds=[int(i) for i in (x.min(),y.min(),x.max()+1,y.max()+1)]
        images={}
        for key,drop in [('main',[t]),('all',targets)]:
            if key=='all' and len(drop)==1:continue
            keep=[a for a in range(len(p['layers'])) if a not in drop]
            n=dict(p,layers=[p['layers'][a] for a in keep])
            op=p.get('operator',{})
            if op.get('order'):
                n['operator']=dict(op,order=[keep.index(a) for a in op['order'] if a in keep])
            b=encode(e.render(n))
            file=str(j)+'-'+key+'.png'
            (out/file).write_bytes(b)
            images[key]=[file,hashlib.sha256(b).hexdigest()]
        jobs.append(dict(index=j,kind=c,images=images,bounds=bounds))
    save('omit_'+method+str(worker),jobs)
    print(method,worker,len(jobs))

def detect():
    import torch
    from PIL import Image
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
    weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model=fasterrcnn_resnet50_fpn_v2(weights=weights).eval().cuda()
    trans=weights.transforms()
    jobs=sorted([r for m in ['enact','consensus'] for i in range(3) for r in read('omit_'+m+str(i))],key=lambda r:r['index'])
    queue=[(i,k,f,h) for i,q in enumerate(jobs) for k,(f,h) in q['images'].items()]
    for q in jobs:q['scores']={}
    with torch.inference_mode():
        for start in range(0,len(queue),4):
            work=queue[start:start+4]
            inputs=[]
            for _,_,f,h in work:
                p=Path('omitted',f)
                assert hashlib.sha256(p.read_bytes()).hexdigest()==h
                with Image.open(p) as im:inputs.append(trans(im.convert('RGB')).cuda())
            for (i,k,_,_),pred in zip(work,model(inputs)):
                name=jobs[i]['kind']
                jobs[i]['scores'][k]=max([float(s) for a,s in zip(pred['labels'].tolist(),pred['scores'].tolist()) if weights.meta['categories'][a]==name]+[0.])
            if start%128==0:print(start,len(queue),flush=True)
    save('omit_scores',jobs)

def report():
    boxes=read('natural_boxes')
    stages=read('stage_scores')
    rows=read('omit_scores')
    assert len(rows)==len(stages)==288
    out={}
    for j,(r,s) in enumerate(zip(rows,stages)):
        assert r['index']==j and r['kind']==s['kind']
        v=out.setdefault(s['method'],dict(n=0,found=0,aligned=0,strict=0,main_removed=0,all_removed=0,extra=0,extra_aligned=0,extra_without_main=0))
        v['n']+=1
        conf,box=boxes[s['method']+'/'+s['key']][s['kind']]
        if conf<.5:continue
        a,b,c,d=box;x,y,u,w=r['bounds']
        area=max(0,min(c,u)-max(a,x))*max(0,min(d,w)-max(b,y))
        iou=area/((c-a)*(d-b)+(u-x)*(w-y)-area)
        v['found']+=1
        v['aligned']+=int(iou>=.5)
        v['strict']+=int(iou>=.5 and r['scores']['main']<.5)
        v['main_removed']+=int(r['scores']['main']>=.5)
        v['all_removed']+=int(r['scores'].get('all',r['scores']['main'])>=.5)
        if s['scores']['placed']<.5:
            v['extra']+=1
            v['extra_aligned']+=int(iou>=.5)
            v['extra_without_main']+=int(r['scores']['main']>=.5)
    print(out);save('omission',out)
if __name__=='__main__':dict(render=render,detect=detect,report=report)[sys.argv[1]]()
