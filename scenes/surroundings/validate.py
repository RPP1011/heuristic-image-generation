"""Audit the surface estimates from validation captions separately from image generation."""
import json
from pathlib import Path
import numpy as np

def main():
    rows=np.array(json.loads(Path('predictions.json').read_text()))
    model=json.loads(Path('surface.json').read_text())
    assert len(set(rows[:,0]))==len(rows)
    def collapse(x,labels):
        groups=dict(wood='floor',rug='floor',brick='wall',stone='wall',panels='wall',tiles='wall')
        return np.array([0]+[labels.index(groups.get(t,t))+1 for t in labels])[x]
    report={}
    for axis,labels in enumerate(['base','back']):
        for level in ['exact','coarse']:
            x=rows[rows[:,1+axis]!=0,1+axis::2]
            if level=='coarse':x=collapse(x,model[labels])
            correct=x[:,1:]==x[:,0,None]
            rng=np.random.default_rng(346878)
            delta=correct[:,-1].astype(float)-correct[:,1]
            boot=np.concatenate([rng.choice(delta,(200,len(x))).mean(1) for _ in range(25)])
            info=dict(n=len(x),rates=dict(zip(('prior','previous','independent','paired','rendered'),correct.mean(0).tolist())),
                rendered_minus_previous=[float(delta.mean()),*np.percentile(boot,[2.5,97.5]).tolist()])
            print(labels,level,info)
            report[labels+'_'+level]=info
    Path('validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
