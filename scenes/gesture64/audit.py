"""Novelty and contact in the program, independent of the external image scores."""
from gesture import atlas
from plan import read,save
import numpy as np

def main():
    db=atlas()
    ids=[q[0] for q in db.poses]
    results={}
    for g in ['natural','fresh']:
        for m in ['idle','gesture','joint','reach','bundle','aspect']:
            rows=read(g+'_'+m)
            figures=[];active=0;paired=0
            for k,p in rows.items():
                actors=[q['figure'] for q in p['layers'] if 'figure' in q]
                active+=bool(actors);paired+=any('partner' in q for q in actors)
                for r in actors:
                    xy=np.array(r['xy'])
                    pelvis=xy[7:9].mean(0)
                    length=np.linalg.norm(xy[1:3].mean(0)-pelvis)
                    points=(xy-pelvis)/length
                    d=np.square(db.xy-points).sum(2).mean(1)
                    j=int(d.argmin())
                    record=dict(key=k,sources=r['images'],closest=ids[j],rms=round(float(np.sqrt(d[j])),6))
                    if 'ik' in r:
                        record.update(before=r['ik']['before'],after=r['ik']['after'])
                    figures.append(record)
            def summary(vals):return np.percentile(vals,[0,50,95,100]).round(5).tolist() if vals else []
            results[g+'/'+m]=dict(active=active,paired=paired,figures=figures,
                sources=len({i for f in figures for i in f['sources']}),
                proximity=summary([f['rms'] for f in figures]),source_nearest=sum(f['closest'] in f['sources'] for f in figures),
                before=summary([f['before'] for f in figures if 'before' in f]),after=summary([f['after'] for f in figures if 'after' in f]))
            print(g,m,active,paired,len(figures),results[g+'/'+m]['proximity'])
    save('audit',results)
    print('AUDIT')
if __name__=='__main__':main()