"""Fit an inspectable placement cost and test it on groups of unseen classes."""
from pathlib import Path
import json,subprocess
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from collections import defaultdict

def train(X,y):
    return RandomForestRegressor(n_estimators=12,max_depth=6,min_samples_leaf=48,
                max_features=.8,n_jobs=1,random_state=6711).fit(X,y)
def export(est):
    d=est.tree_
    return dict(axis=d.feature.tolist(),cut=d.threshold.round(8).tolist(),
        value=d.value.reshape(-1).round(6).tolist(),left=d.children_left.tolist(),right=d.children_right.tolist())

def main():
    subprocess.run(['node','examples.js'],check=True)
    rows=json.loads(Path('observations.json').read_text())
    X=np.array([r[8:] for r in rows]);y=np.array([r[7] for r in rows])
    groups=[r[0] for r in rows]
    pred=np.zeros_like(y)
    for tr,te in GroupKFold(5).split(X,y,groups):
        assert not set(groups[i] for i in tr)&set(groups[i] for i in te)
        pred[te]=train(X[tr],y[tr]).predict(X[te])
    est=train(X,y)
    labels=['mask','aspect','shift','local','uncovered','near','context','ray','fill','edge','x','y','dx','dy']
    model=dict(features=labels,trees=[export(t) for t in est.estimators_],
               importance=dict(zip(labels,est.feature_importances_.round(5).tolist())))
    Path('model_fit.json').write_text(json.dumps(model,separators=(',',':'))+'\n')
    by=defaultdict(list)
    for i,r in enumerate(rows):by[tuple(r[:3])].append(i)
    raw=np.array([r[6] for r in rows])
    scores={'global':X[:,0]+.095*X[:,1]+10*X[:,2],
            'fixed':X[:,0]+.095*X[:,1]+.148*X[:,2]+.99*X[:,4]+.45*X[:,5]+.18*X[:,7],
            'trees':pred,'regularized':pred+.34*X[:,4]+.028*X[:,2],'oracle':raw}
    results=[]
    for key,ix in by.items():
        results.append(dict(block=list(key),average=float(raw[ix].mean()),
            **{m:float(raw[ix[np.argmin(a[ix])]]) for m,a in scores.items()}))
    summary={m:float(np.mean([r[m] for r in results])) for m in ['average',*scores]}
    Path('fit_report.json').write_text(json.dumps(dict(candidates=len(rows),blocks=len(results),
        classes=len(set(groups)),error=summary,importance=model['importance']),indent=2)+'\n')
    Path('costs.json').write_text(json.dumps(results,separators=(',',':'))+'\n')
    print(summary,model['importance'])
if __name__=='__main__':main()
