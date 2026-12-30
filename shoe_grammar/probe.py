"""Post hoc test of the information in a bag of anonymous rule occurrences."""
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from audit import flatten
from grammar import parse

def features(rows,book):
    out=np.zeros((len(rows),len(book)),np.float32)
    for j,row in enumerate(rows):
        for root in parse(row,book):
            for node in flatten(root,book):
                out[j,node[0]-8]+=1
    return out

def run():
    db=np.load('masks.npz')
    rows=np.load('disks.npy')
    y=db['classes']
    train=db['split']<8
    val=db['split']==8
    test=db['split']==9
    def probe(x):
        x=csr_matrix(x)
        scores=[]
        for c in [.01,.1,1.,10.]:
            clf=LogisticRegression(max_iter=3000,C=c,class_weight='balanced')
            clf.fit(x[train],y[train])
            scores.append((balanced_accuracy_score(y[val],clf.predict(x[val])),c,clf))
        v,c,clf=max(scores,key=lambda t:t[0])
        return dict(C=c,validation=float(v),test=float(balanced_accuracy_score(y[test],clf.predict(x[test]))))
    hist=np.stack([(rows[:,:,0]==r).sum(1) for r in range(16)],axis=1)
    result={'radii':probe(hist)}
    for name in ['grammar','shuffled']:
        f=features(rows,json.loads(Path(name+'.json').read_text()))
        result[name]=probe(f)
        result['radii_and_'+name]=probe(np.c_[hist,f])
        print(result,flush=True)
    Path('probe.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':run()
