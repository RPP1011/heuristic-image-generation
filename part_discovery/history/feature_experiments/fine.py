"""Exploratory scale check. Add one direct 288px full-frame view to the frozen model."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['WHEEL_FINE_ONLY']='1'
from hough import *
import encode_cpu as cpu
from concurrent.futures import ProcessPoolExecutor
from evaluate import merged,paired
PARENT_NAMES=['ridge_center','ridge_pooled','ridge_ordered','hough_center','hough_pooled','hough_ordered']
def run(i):
    m=target(i,annotations)
    img=cpu.cv2.imread(f'photos/{i}.jpg',cpu.cv2.IMREAD_COLOR|cpu.cv2.IMREAD_IGNORE_ORIENTATION)
    img=cpu.cv2.resize(img,(288,288),interpolation=cpu.cv2.INTER_AREA)[:,:,::-1].astype('f')
    a=cpu.words(img,288)
    b,_=cpu.composite(a)
    x=np.stack([a[2:-2,2:-2].ravel(),b.ravel()],1)[None]
    assert x.shape==(1,89**2,2)
    z=normalize(fast(x,st),st)
    v={k:view(z,k.split('_')[1])@w[k] for k in PARENT_NAMES[:3]}
    v.update(scores(x,ht))
    prev=pred[str(i)];results={}
    for k,r in v.items():
        pos=point(r[0]);best=pos if pos[3]>prev[k][3] else prev[k]
        results[k]=dict(point=best,hit=bool(check(m,[best[:2]])[0]),fine=pos)
    results['available']=int(check(m,XY[:,:2]).sum())
    return results
def main():
    groups=load('groups')
    result={}
    with ProcessPoolExecutor(5) as pool:
        for g in ['cars','reserve','bikes']:
            ids=groups[g]
            for j,(i,row) in enumerate(zip(ids,pool.map(run,ids,chunksize=3)),1):
                result[i]=row
                if j%50==0:info(g,j)
            save('fine_points',result)
    summary={}
    for g in ['cars','reserve','bikes']:
        ids=groups[g];values={}
        for k in PARENT_NAMES:
            a=np.array([result[i][k]['hit'] for i in ids])
            b=np.array([good[str(i)][k] for i in ids])
            values[k]=dict(count=int(a.sum()),n=len(a),vs_original=paired(a,b))
        values['unreachable']=sum(not result[i]['available'] and not details[str(i)]['available'] for i in ids)
        summary[g]=values
    save('fine_results',summary);print(summary)
if __name__=='__main__':
    st=dict(np.load('learned.npz'));w=dict(np.load('readout.npz'));ht=dict(np.load('hough.npz'))
    annotations=load('targets');pred=merged();good=load('verdict');details=load('details')
    assert M==89**2
    main()
