"""External keypoint diagnostic. Never used to generate or select a scene."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
def read(name):return json.loads(Path(name+'.json').read_text())
def save(name,x):Path(name+'.json').write_text(json.dumps(x,separators=(',',':'))+'\n')
def cases():
    for group in ('natural','fresh'):
        for k,p in sorted(read(group+'_context').items()):
            actors=[a['figure'] for a in p['layers'] if 'figure' in a]
            if len(actors)==1:yield group,k,np.array(actors[0]['xy'])
def infer():
    import torch
    from PIL import Image
    from torchvision.models.detection import keypointrcnn_resnet50_fpn,KeypointRCNN_ResNet50_FPN_Weights
    w=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
    model=keypointrcnn_resnet50_fpn(weights=w).eval().cuda()
    tasks=[]
    for g in ('natural','fresh'):
        h=read(g+'_hashes')
        for m,hashes in h.items():
            for group,k,xy in cases():
                if g==group:tasks.append((g,m,k,hashes[k][0]))
    rows={}
    with torch.inference_mode():
        for start in range(0,len(tasks),4):
            part=tasks[start:start+4]
            images=[]
            for g,m,k,digest in part:
                p=Path(g,m,k+'.png')
                assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
                images.append(w.transforms()(Image.open(p).convert('RGB')).cuda())
            for (g,m,k,digest),o in zip(part,model(images)):
                score=float(o['scores'][0]) if len(o['scores']) else 0.
                pred=np.round(o['keypoints'][0,[0,*range(5,17)],:2].cpu().numpy().astype(float),3).tolist() if score else []
                rows['/'.join((g,m,k))]=[score,pred]
            if start%100==0:print(start,len(tasks),w)
    save('keypoint_rows',rows)
def report():
    from report import interval
    rows=read('keypoint_rows')
    methods=sorted(read('natural_hashes'),key=lambda m:m!='context')
    samples=list(cases())
    assert len(rows)==len(samples)*len(methods)
    ids=[int(k[:2])+(96 if g=='natural' else 0) for g,k,_ in samples]
    out={'cases':len(samples),'prompts':len(set(ids))}
    for m in methods:
        a=[]
        for g,k,xy in samples:
            score,pred=rows['/'.join((g,m,k))]
            direct=swapped=0.
            if score>=.5 and m!='reference':
                pp=np.array(pred)
                def hits(y):return (np.linalg.norm(y-xy,axis=1)<=.1*np.ptp(xy,axis=0).max()).mean()
                direct=hits(pp)
                swapped=hits(pp[[0,2,1,4,3,6,5,8,7,10,9,12,11]])
            a.append([score,score>=.5,direct,max(direct,swapped)])
        v=np.array(a)
        if m=='context':base=v
        n=2 if m=='reference' else 4
        out[m]=dict(zip(['score','detected','strict','symmetric'][:n],v.mean(0).round(6).tolist()))
        if m!='context' and m!='reference':
            out[m]['delta']=interval(v[:,3]-base[:,3],ids)
    save('keypoints',out);print(out)
if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:infer()
