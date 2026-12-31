"""Recognition without scene context and nearest source recovery on common view models."""
import sys,json
from pathlib import Path
import numpy as np
def read(n):return json.loads(Path(n+'.json').read_text())
def write(n,r):Path(n+'.json').write_text(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n')
arms=["joint","anchor","pool","bands","seam","weave","outline"]
def generate():
    import cv2 as cv
    from weave import Weave,registered,reconstruct
    from alloy import raw,material,paths,gray,extend
    a=Weave('weave')
    f=a.lib
    ids=sorted({int(k) for vv in f.db.values() for v in vv for k in v['samples']})
    names=sorted([k for k,v in f.db.items() if len(v[0]['samples'])==7])
    assert len(names)==80
    def descriptor(z,m):
        d=cv.resize(gray(extend(z,m)),(24,24),interpolation=cv.INTER_AREA).ravel()
        d-=d.mean()
        return d/max(.001,np.linalg.norm(d))
    bank=np.stack([descriptor(raw(a.lib,k),paths(a.lib.get(k)['outline'])>0) for k in ids])
    bank=np.vstack([bank,bank.reshape(-1,24,24)[:,:,::-1].reshape(len(ids),-1)])
    root=Path('isolated');root.mkdir(exist_ok=True)
    rows=[]
    for g in ('natural','fresh'):
        logs={m:read(g+'_'+m) for m in arms[:-1]}
        ps=read('natural' if g=='natural' else 'holdout')
        for k,plan in sorted(logs['weave'].items()):
            if not any('quilt' in q for q in plan['layers']):continue
            p=a.plan(ps[int(k[:2])]['text'],plan['seed'])
            for j,q in enumerate(plan['layers']):
                if 'quilt' not in q:continue
                op=q['quilt']
                old=p['layers'][j]
                assert old['donors']==q['donors'] and old['quilt']==op
                row=dict(group=g,key=k,layer=j,name=q['kind'],category=names.index(q['kind']) if q['kind'] in names else None,
                         ids=op['ids'],pair=q['donors'],model=op['key'],scores={})
                tiles,base,prior=registered(a.lib,old)
                row['images']=op['images']
                row['local']=q['coverage']
                for m in arms:
                    if m=='joint':
                        z,inside,*_=material(a.lib,old)
                        ratio=logs[m][k]['layers'][j]['ratio']
                    elif m=='outline':z=np.full_like(z,49)
                    else:
                        spec=logs[m][k]['layers'][j]
                        z,weight,trace=reconstruct(tiles,base,prior,spec['quilt'])
                        inside=base
                        ratio=spec['ratio']
                    if m!='outline':
                        sim=bank@descriptor(z,inside)
                        score=np.maximum(*np.split(sim,2))
                        nearest=int(score.argmax())
                        sources=row['pair'] if m=='joint' else row['ids'][:1] if m=='anchor' else row['ids']
                        row['scores'][m]=dict(nearest=ids[nearest],used=ids[nearest] in sources,similarity=round(float(score[nearest]),6),
                          rank=int(1+np.sum(score>max(score[ids.index(o)] for o in sources))))
                    if row['category'] is None:continue
                    # Show every method at a standard scale on the same neutral field.
                    canvas=np.full((256,256,3),231,np.uint8)
                    h=max(1,round(214*min(1,1/ratio)));w=max(1,round(214*min(1,ratio)))
                    x=(256-w)//2;y=(256-h)//2
                    canvas[y:y+h,x:x+w]=cv.resize(np.where(inside[:,:,None],z,231).astype('uint8'),(w,h))
                    assert cv.imwrite(str(root/(str(len(rows))+'_'+m+'.png')),canvas)
                rows.append(row)
        print(g,len(rows),flush=True)
    write('objects',dict(rows=rows,names=names,sources=len(ids)))
def evaluate():
    from PIL import Image
    import torch,open_clip
    data=read('objects')
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    tasks=[(i,m) for i,r in enumerate(data['rows']) if r['category'] is not None for m in arms]
    with torch.inference_mode():
        tok=open_clip.get_tokenizer('ViT-B-32-quickgelu')
        emb=model.encode_text(tok(['a photo of a '+w for w in data['names']]).cuda(),normalize=True)
        for start in range(0,len(tasks),48):
            batch=tasks[start:start+48];imgs=[]
            for i,m in batch:
                with Image.open('isolated/'+str(i)+'_'+m+'.png') as img:imgs.append(prep(img.convert('RGB')))
            sim=(model.encode_image(torch.stack(imgs).cuda(),normalize=True)@emb.T).cpu().numpy()
            for (i,m),v in zip(batch,sim):
                r=data['rows'][i]
                r.setdefault('ranks',{})[m]=[1+int((v>v[r['category']]).sum()),data['names'][int(v.argmax())]]
    write('objects_scored',data)
    print('GRADED',len(tasks))
def report():
    from report import interval
    d=read('objects_scored')
    rows=d['rows']
    out=dict(objects=len(rows),views=len(set(r['model'] for r in rows)),sources=d['sources'],n_by_support={},reuse={},recognition={})
    for n in (1,2,3):out['n_by_support'][n]=sum(len(r['ids'])==n for r in rows)
    for m in arms[:-1]:
        a=[r['scores'][m] for r in rows]
        out['reuse'][m]=dict(top=sum(t['used'] for t in a),
            pair=sum(t['nearest'] in r['pair'] for t,r in zip(a,rows)),top5=sum(t['rank']<=5 for t in a),
            similarity=np.percentile([t['similarity'] for t in a],[10,50,90]).round(5).tolist())
    use=[r['local'] for r in rows]
    out['concentration']=dict(single=sum(len(x)==1 for x in use),
        max_weight=np.percentile([max(x) for x in use],[10,50,90]).round(5).tolist(),
        effective_median=round(float(np.median([1/np.square(x).sum() for x in use])),4),
        at_least_two=sum(sum(t>=.10 for t in x)>=2 for x in use))
    known=[r for r in rows if r['category'] is not None]
    out['eligible']=len(known);out['classes']=len(set(r['category'] for r in known))
    hits={}
    for m in arms:
        ranks=np.array([r['ranks'][m][0] for r in known])
        hits[m]=(ranks==1).astype(int)
        out['recognition'][m]=dict(top=int(sum(hits[m])),top5=int(sum(ranks<=5)),median=float(np.median(ranks)))
    groups=np.array([int(r['key'][:2])+(96 if r['group']=='natural' else 0) for r in known])
    out['vs']={m:interval(hits['weave']-v,groups,True,96) for m,v in hits.items() if m!='weave'}
    source=np.array([int(r['key'][:2])+(96 if r['group']=='natural' else 0) for r in rows])
    out['texture_gap']={}
    for m in arms[:-2]:
        err=[r['scores']['weave']['similarity']-r['scores'][m]['similarity'] for r in rows]
        out['texture_gap'][m]=interval(np.array(err),source,True,96)
    write('isolation',out)
    print(out,flush=True)
if __name__=='__main__':dict(generate=generate,evaluate=evaluate,report=report)[sys.argv[1]]()
