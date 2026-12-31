"""Object-level diagnostic using the previous experiment's plan, held fixed."""
from splice import *
from press import get_db,outline_program,draw_plate
from isolate import normalize
import audit
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import sys

modes=['press','rigid','single','blend','straight','splice']

def compare(p,data,alpha):
    # Same silhouette pool, two reflections and 80x80 normalized audit as experiment 54.
    ids,masks=audit.cohort(p['kind'],p['view'])
    m=alpha>.5
    z=audit.align(m,m)>.5
    g=audit.align(gray(data),m)
    scores=np.sum(masks&z,(1,2))/np.sum(masks|z,(1,2))
    corr=[]
    for i in audit.DB['classes'][p['kind']][p['view']]['ids']:
        old,raw=audit.exemplar(i)
        s=audit.align(old,old)>.5
        r=audit.align(raw,old)
        for u,v in [(s,r),(s[:,::-1],r[:,::-1])]:
            valid=u&z
            if valid.sum()<40:continue
            a=g[valid];b=v[valid]
            a=a-a.mean();b=b-b.mean()
            corr.append((float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)+1.e-5)),i))
    value,index=max(corr,default=(0,None))
    return dict(iou=round(float(scores.max()),5),shape=ids[int(scores.argmax())//2],
                corr=round(value,5),appearance=index)

def task(args):
    k,j,p=args
    p['extent']=.42
    entry=dict(key=k,layer=j,label=p['kind'],source=p['source'],annotation=p['annotation'],
               donors=p['donors'],images=p['images'],measurements={})
    for mode in modes:
        if mode in ('press','rigid'):a,m=draw_plate(audit.DB,templates,p,(61,53,38),mode)
        else:a,m=paint(atlas,p,mode)
        stats=compare(p,a,m)
        if mode in ('straight','splice'):stats['fraction']=p['fraction']
        entry['measurements'][mode]=stats
        Path('panels',f'{k}_{j}_{mode}.png').write_bytes(encode(normalize(a,m)))
    return entry

if __name__=='__main__':
    audit.DB=model();templates=get_db();atlas=Atlas()
    audit.GROUPS=read('groups')
    audit.LOOKUP={a['id']:a for entries in audit.GROUPS.values() for g in entries for a in g['rows']}
    Path('panels').mkdir(exist_ok=True)
    plans=read('../motif/confirm/programs')
    todo=[(k,j,p) for k,r in plans.items() for j,p in enumerate(select(atlas,outline_program(templates,r))['layers'])]
    if '--smoke' in sys.argv:todo=todo[:5]
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(task,todo))
    save('panel_index',dict(rows=rows,labels=sorted(audit.DB['classes'])))
    print('PANELS',len(rows))
