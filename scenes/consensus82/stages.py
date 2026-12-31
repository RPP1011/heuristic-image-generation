"""Compare one planned prop at a time. No stage scores reach the generator."""
from pathlib import Path
import sys,json,hashlib
def read(f):return json.loads(Path(f+'.json').read_text())
def save(f,v):Path(f+'.json').write_text(json.dumps(v,separators=(',',':'),sort_keys=True)+'\n')
def render():
    import numpy as np,cv2 as cv
    from consensus import Consensus
    from alloy import material,raw,paths
    from gesture import prop_layer
    from stream import encode
    method=sys.argv[2]
    e=Consensus(method)
    logs=read('natural_'+method)
    out=Path('stages');out.mkdir(exist_ok=True)
    jobs=[]
    for i,row in enumerate(read('natural')):
        for j,seed in enumerate(row['seeds']):
            key=f'{i:02d}-{j}'
            p=e.plan(row['text'],seed)
            assert hashlib.sha256(encode(e.render(p))).hexdigest()==logs[key]['sha']
            for c in row['pair']:
                choices=[l for l in p['layers'] if l['kind']==c]
                if c=='person' or not choices:continue
                q=max(choices,key=lambda l:l['extent'])
                z,m,x,y,w=material(e.lib,q)
                a,b=q['donors']
                job=dict(method=method,key=key,kind=c,donors=[a,b],count=len(choices),images={})
                def put(label,data,mask,ratio=None,position=None):
                    canvas=np.full((1024,1024,3),192,'uint8')
                    if position is None:
                        width=round(660*min(1,ratio));height=round(660*min(1,1/ratio))
                        data=cv.resize(np.clip(data,0,255).astype('uint8'),(width,height))
                        mask=cv.resize(mask.astype('f'),(width,height))
                        position=((1024-width)//2,(1024-height)//2)
                    u,v=position
                    h,d=data.shape[:2]
                    l,r=max(0,u),min(1024,u+d)
                    t,s=max(0,v),min(1024,v+h)
                    if t<s and l<r:
                        mat=mask[t-v:s-v,l-u:r-u,None].astype('f')
                        canvas[t:s,l:r]=np.clip(mat*data[t-v:s-v,l-u:r-u]+(1-mat)*192,0,255)
                    buf=encode(canvas)
                    f=method+'-'+str(len(jobs))+'-'+label+'.png'
                    (out/f).write_bytes(buf)
                    job['images'][label]=[f,hashlib.sha256(buf).hexdigest()]
                for n,k,r in zip(['first','second'],[a,b],q['source_ratios']):
                    put(n,raw(e.lib,k),paths(e.lib.get(k)['outline'])>0,r)
                put('warped',y,m,q['ratio'])
                put('fused',z,m,q['ratio'])
                pic,mask,u,v=prop_layer(e.lib,q)
                put('placed',pic,mask,position=(u,v))
                jobs.append(job)
    save('stage_inputs_'+method,jobs)
    print(len(jobs),'PROPS')
def detect():
    import torch
    from PIL import Image
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
    weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model=fasterrcnn_resnet50_fpn_v2(weights=weights).eval().cuda()
    trans=weights.transforms()
    jobs=read('stage_inputs_enact')+read('stage_inputs_consensus')
    queue=[(i,k,f,h) for i,q in enumerate(jobs) for k,(f,h) in q['images'].items()]
    for q in jobs:q['scores']={}
    with torch.inference_mode():
        for start in range(0,len(queue),4):
            work=queue[start:start+4]
            inputs=[]
            for _,_,f,h in work:
                p=Path('stages',f)
                assert hashlib.sha256(p.read_bytes()).hexdigest()==h
                with Image.open(p) as im:inputs.append(trans(im.convert('RGB')).cuda())
            for (i,k,_,_),pred in zip(work,model(inputs)):
                name=jobs[i]['kind']
                jobs[i]['scores'][k]=max([float(s) for a,s in zip(pred['labels'].tolist(),pred['scores'].tolist()) if weights.meta['categories'][a]==name]+[0.])
            if start%128==0:print(start,len(queue),flush=True)
    save('stage_scores',jobs)
def report():
    rows=read('stage_scores')
    boxes=read('natural_boxes')
    for r in rows:r['scores']['scene']=boxes[r['method']+'/'+r['key']][r['kind']][0]
    def summary(jobs):
        counts={k:sum(r['scores'][k]>=.5 for r in jobs) for k in rows[0]['scores']}
        transitions={}
        for a,b in [('second','warped'),('warped','fused'),('fused','placed'),('placed','scene')]:
            transitions[a+'_'+b]=dict(lost=sum(r['scores'][a]>=.5>r['scores'][b] for r in jobs),
                gained=sum(r['scores'][b]>=.5>r['scores'][a] for r in jobs))
        return dict(n=len(jobs),detected=counts,changes=transitions)
    from report import interval
    import numpy as np
    out={}
    for m in ('enact','consensus'):
        jobs=[r for r in rows if r['method']==m]
        out[m]=dict(all=summary(jobs),single=summary([r for r in jobs if r['count']==1]))
    n=len(rows)//2
    assert n>0 and all((a['kind'],a['key'])==(b['kind'],b['key']) for a,b in zip(rows[:n],rows[n:]))
    groups=[int(a['key'][:2]) for a in rows[:n]]
    delta=out['paired']={}
    for stage in rows[0]['scores']:
        v=np.array([int(r['scores'][stage]>=.5) for r in rows])
        delta[stage]=interval(v[n:]-v[:n],groups,True,24)
    print(out);save('stages',out)
if __name__=='__main__':dict(render=render,detect=detect,report=report)[sys.argv[1]]()
