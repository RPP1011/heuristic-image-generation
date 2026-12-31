"""Measure local invertibility and silhouette motion before lighting and placement."""
from stream import *
from flow import FULL,slope
from plan import read,save

def iou(x,y):return float((x&y).sum()/(x|y).sum())
def main():
    e=Stream()
    rows=[]
    for row in read('focus')[::2]:
        for seed in row['seeds']:
            p=e.plan(row['text'],seed)['layers'][0]
            assert p['kind']=='region'+row['target']
            t,d=masks(e.lib,p)
            delta=solve(t,d)
            coords=FULL+delta
            u=np.diff(coords,axis=1)[:-1]
            v=np.diff(coords,axis=0)[:,:-1]
            det=u[...,0]*v[...,1]-u[...,1]*v[...,0]
            assert det.min()>0 and slope(delta)<.821
            x,m,w=form(e.lib,p,'stream')
            a,b=surface_stream(e.lib,dict(p,strength=0.),'stream')
            c,h=surface_stream(e.lib,p.copy(),'donor')
            assert np.array_equal(a,c) and np.array_equal(b,h)
            rows.append(dict(term=row['term'],seed=seed,images=p['images'],
                slope=slope(delta),minimum_area=float(det.min()),
                rms=float(w*np.sqrt((delta**2).sum(2)[m].mean())),
                before=iou(t,d),after=iou(t,m),retained=iou(d,m)))
    vals={k:np.percentile([r[k] for r in rows],[0,5,50,95,100]).round(5).tolist()
          for k in ['slope','minimum_area','rms','before','after','retained']}
    vals['improved']=sum(r['after']>r['before'] for r in rows)
    print(vals,len(rows),'AUDIT')
    save('audit',dict(percentiles=vals,rows=rows))
if __name__=='__main__':main()