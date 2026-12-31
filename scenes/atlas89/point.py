"""Evaluate on unseen photographs. Panoptic labels enter only here, after learning."""
from learn import *
from collections import defaultdict
import io,sys
def evaluate():
    with np.load('vocab.npz',allow_pickle=False) as z:
        lookup={w:i for i,w in enumerate(z['words'].tolist())}
        avg,std,c,lift,base=[z[k] for k in ('avg','std','centers','lift','base')]
        assert not any(withheld(i) for i in z['ids'])
    with zipfile.ZipFile('pan.zip') as z:
        db=json.load(z.open('annotations/panoptic_train2017.json'))
        masks=zipfile.ZipFile(io.BytesIO(z.read('annotations/panoptic_train2017.zip')))
    labels={v['id']:v for v in db['categories']}
    ann={q['image_id']:q for q in db['annotations']}
    y,x=np.indices((D,D));center=-((x-5.5)**2+(y-5.5)**2).ravel()
    rng=np.random.default_rng(890913)
    perm=rng.permutation(K)
    rows=[];matched=[];descs=[];all_ids=[]
    for i,b,w in photos():
        if not withheld(i) or i not in ann:continue
        feats=np.clip((features(b)-avg)/std,-5,5)
        codes=closest(feats,c)
        row=ann[i]
        tokens=[lookup[s] for s in w if s in lookup]
        if tokens:
            vec=lift[tokens].mean(0)
            hist=np.sqrt(np.bincount(codes,minlength=K));hist/=hist.sum()
            descs.append(hist-base);matched.append(vec);all_ids.append(i)
        data=masks.read('panoptic_train2017/'+row['file_name'])
        m=cv.imdecode(np.frombuffer(data,np.uint8),1).astype('i')
        ids=m[:,:,2]+m[:,:,1]*256+m[:,:,0]*65536
        parts=defaultdict(list)
        for v in row['segments_info']:parts[v['category_id']].append(v['id'])
        for k,regions in parts.items():
            cat=labels[k]
            phrase=terms(cat['name'].replace('-merged','').replace('-other','').replace('-stuff',''))
            names=[s for s in phrase if s in lookup]
            if not names:continue
            m=cv.resize(np.isin(ids,regions).astype('f'),(D,D),interpolation=cv.INTER_AREA).ravel()
            pos=m>=.5;neg=m<=.05
            if pos.sum()<3 or neg.sum()<3:continue
            field=lift[[lookup[t] for t in names]].mean(0)
            stats=dict()
            for name,score in [('center',center),('shuffled',field[perm[codes]]),('atlas',field[codes])]:
                diff=score[pos,None]-score[neg]
                stats[name]=[round(float((np.mean(diff>0)+.5*np.mean(diff==0))),6),
                    round(float(m[score==score.max()].mean()),6)]
            rows.append(dict(id=i,category=cat['name'],words=names,mentioned=any(t in w for t in names),
                thing=bool(cat['isthing']),area=round(float(m.mean()),6),stats=stats))
    save('localized',rows)
    sim=np.stack(matched)@np.stack(descs).T
    # Assign each pair of five-caption bundles jointly to two photographs.
    gap=np.diag(sim)[None,:]+np.diag(sim)[:,None]-sim-sim.T
    accuracy=((gap>0)+.5*(gap==0)).sum(1)-.5
    save('crossmatch',dict(ids=all_ids,correct=accuracy.tolist(),rank=(1+(sim>np.diag(sim)[:,None]).sum(1)).tolist()))
def report():
    out={}
    data=read('localized')
    for scope in ['all','thing','stuff','mentioned','unmentioned']:
        rows=[r for r in data if scope=='all' or (scope=='thing' and r['thing']) or (scope=='stuff' and not r['thing']) or
            (scope=='mentioned' and r['mentioned']) or (scope=='unmentioned' and not r['mentioned'])]
        ids,ix=np.unique([q['id'] for q in rows],return_inverse=True)
        counts=np.bincount(ix)
        rng=np.random.default_rng(89351)
        rep=rng.integers(0,len(ids),(5000,len(ids)))
        s=out[scope]=dict(n=len(rows),photos=len(ids),classes=len(set(q['category'] for q in rows)),
            area=round(float(np.mean([r['area'] for r in rows])),6))
        v={m:np.array([r['stats'][m] for r in rows]) for m in ('shuffled','center','atlas')}
        for k,a in v.items():
            s[k]=a.mean(0).round(6).tolist()
            if k=='atlas':continue
            seq=[]
            for col in (v['atlas']-a).T:
                b=np.bincount(ix,weights=col)[rep].sum(1)/counts[rep].sum(1)
                seq.append(np.round([col.mean(),*np.percentile(b,[2.5,97.5])],6).tolist())
            s['minus_'+k]=seq
    c=read('crossmatch')
    n=len(c['ids'])
    out['pairs']=dict(images=n,n=n*(n-1)//2,accuracy=sum(c['correct'])/n/(n-1),
         top1=c['rank'].count(1),median=float(np.median(c['rank'])))
    save('pointing',out)
    for k,v in out.items():print(k,v.get('atlas'),v.get('center'),v.get('accuracy'))
if __name__=='__main__':
    if '--report' not in sys.argv:evaluate()
    report()
