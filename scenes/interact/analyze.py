"""Recompute image-level results and validation errors from the frozen archives."""
from pathlib import Path
import gzip,json,math
import numpy as np
from build import packed
MODES=['rules','blind','joint','snap']

def ci(vals):
    a=np.asarray(vals,float)
    rng=np.random.default_rng(4478)
    means=np.concatenate([a[rng.integers(len(a),size=(250,len(a)))].mean(axis=1) for _ in range(40)])
    return [float(a.mean()),*np.percentile(means,[2.5,97.5]).tolist()]

def boxes(person,prop):
    x,y,w,h=person
    X,Y,W,H=prop
    return np.array([abs(2*(X-x)+W-w)/(W+w),(2*(Y-y)+H-h)/(H+h),.5*math.log(W*H/(w*h))])

def skeleton(points):
    p=np.asarray(points,float)[:,:2]
    hip=p[7:9].mean(0)
    return (p-hip)/np.linalg.norm(p[1:3].mean(0)-hip)

def evaluate():
    rows=json.loads(Path('validation.json').read_text())
    points=json.loads(Path('keypoints.json').read_text())
    path=Path('layouts.json.gz')
    buf=path.read_bytes() if path.exists() else b''.join(p.read_bytes() for p in sorted(Path('layouts').glob('*.chunk')))
    layouts=json.loads(gzip.decompress(buf))
    assert len(rows)==len(layouts)==len(set(r['image'] for r in rows))
    errors=[];cue_changes=0
    for p,draws in zip(rows,layouts):
        assert len(draws)==2
        if not all(d['joint']['active'] for d in draws):continue
        i=draws[0]['joint']['person'];t=draws[0]['joint']['target']
        if draws[0]['joint']['objects'][t]['name']!=p['name']:continue
        truth=np.array(points[str(p['pid'])]).reshape(17,3)[[0,*range(5,17)]]
        gt=skeleton(truth)
        present=truth[:,2]>0
        val=[]
        for draw in draws:
            cue_changes+=int(draw['joint']['id']!=draw['blind']['id'])
            per=[]
            for mode in MODES[:3]:
                trial=draw[mode]['objects']
                assert trial[i]['name']=='person' and trial[t]['name']==p['name']
                joints=skeleton(trial[i]['joints'])
                mirror=joints[[0,2,1,4,3,6,5,8,7,10,9,12,11]]*[-1,1]
                pose=min(np.linalg.norm((j-gt)[present],axis=1).mean() for j in (joints,mirror))
                diff=abs(boxes(trial[i]['box'],trial[t]['box'])-boxes(p['person'],p['prop']))
                per.append([*diff,diff.mean(),pose])
            val.append(per)
        errors.append(np.mean(val,axis=0))
    a=np.array(errors)
    result=dict(total=len(rows),compared=len(a),changed_by_text=cue_changes)
    for k,metric in enumerate(['horizontal','vertical','size','mean_box_error','pose']):
        result[metric]={m:float(a[:,i,k].mean()) for i,m in enumerate(MODES[:3])}
        for j in (0,1):result[metric]['joint-'+MODES[j]]=ci(a[:,2,k]-a[:,j,k])
    return result

def main():
    result={'validation':evaluate()}
    p=json.loads(Path('prompts.json').read_text())
    with packed('archive') as ar:
        scores={(r['method'],r['key']):r for r in json.load(ar.extractfile('scores.json'))}
        det=json.load(ar.extractfile('detections.json'))
        hashes={f:h for h,f in (row.decode().split() for row in ar.extractfile('hashes.txt'))}
        ref=list(map(json.loads,ar.extractfile('reference_run.jsonl')))
        traces={(r['method'],r['key']):r for r in map(json.loads,ar.extractfile('traces.jsonl'))}
    keys=[f'{i:02d}-{j}' for i in range(64) for j in range(2)]
    assert len(scores)==len(det)==len(hashes)==640 and len(ref)==128 and len(traces)==512
    def program(m,k):return traces[m,k]['program']
    active=[];gap=[]
    for k in keys:
        a=program('rules',k)
        for m in MODES[1:]:
            b=program(m,k)
            assert b['setting']==a['setting'] and b['links']==a['links']
            def signature(x):
                return [(o['key'],o['name'],o['ids'],o.get('color'),o.get('form')) for o in x['objects']]
            assert signature(a)==signature(b)
            if not b['interaction']['active']:assert hashes['rules/'+k+'.png']==hashes[m+'/'+k+'.png']
        op=b['interaction']
        if op['active']:
            active.append(k)
            j=program('joint',k)
            assert j['interaction']['id']==op['id']
            assert j['objects'][op['person']]['pose']==b['objects'][op['person']]['pose']
            if op['near']:
                gap.append([op['registration'][name] for name in ('before','after')])
    result['registration']=dict(active=len(active),random=sum(int(k[:2])<32 for k in active),
        eligible=len(gap),changed=sum(hashes['snap/'+k+'.png']!=hashes['joint/'+k+'.png'] for k in keys),
        mean=np.mean(gap,axis=0).tolist(),median=np.median(gap,axis=0).tolist())
    arrays={}
    for m in MODES+['reference']:
        rows=[scores[m,k] for k in keys]
        top=np.array([int(r['rank']==1) for r in rows])
        align=np.array([r['align'] for r in rows])
        aesthetic=np.array([r['aesthetic'] for r in rows])
        out=dict(random=int(top[:64].sum()),interaction=int(top[64:].sum()),overall=int(top.sum()),
            align=float(align.mean()),aesthetic=float(aesthetic.mean()),
            seed_distance=float(np.mean([r['seed_distance'] for r in rows if 'seed_distance' in r])),
            unique=len({hashes[m+'/'+k+'.png'] for k in keys}))
        presence=[]
        for thresh in (.3,.5,.7):
            both=[]
            for k in keys[64:]:
                target=p[int(k[:2])]['name']
                pred=det[m+'/'+k]
                both.append([int(pred.get(name,[0])[0]>=thresh) for name in ('person',target)])
            x=np.array(both)
            out[str(thresh)]=dict(person=int(x[:,0].sum()),prop=int(x[:,1].sum()),both=int(x.prod(1).sum()))
            if thresh==.5:presence=x.prod(1)
        if m=='reference':
            out.update(peak_cuda_mb=max(r['peak_gpu'] for r in ref)/1e6,rss_mb=max(r['rss_kb'] for r in ref)*1024/1e6)
        else:
            out.update(rss_mb=max(traces[m,k]['rss'] for k in keys)/1e6)
        arrays[m]=dict(top=top,random=top[:64],interaction=top[64:],alignment=align,aesthetic=aesthetic,presence=presence)
        result[m]=out
    for a,b in [('blind','rules'),('joint','blind'),('joint','rules'),('snap','joint'),('snap','rules'),('snap','reference')]:
        result[a+'-'+b]={k:ci((v-arrays[b][k]).reshape(-1,2).mean(1)) for k,v in arrays[a].items()}
    for name,file in [('snap','export_ms.json'),('reference','reference_ms.json')]:
        timings=json.loads(Path(file).read_text())
        assert set(timings)=={name+'/'+k+'.png' for k in keys}
        result[name]['replay_median_p95_ms']=np.percentile(list(timings.values()),[50,95]).tolist()
    Path('report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['registration'],result['validation'])
    for m in MODES+['reference']:print(m,result[m])
if __name__=='__main__':main()
