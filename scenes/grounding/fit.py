"""Classical one-vs-rest log-linear caption models with sparse evidence tables."""
from collections import Counter,defaultdict
from pathlib import Path
import json,zipfile,re
import ijson
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import SGDClassifier

def norm(t):
    return ' '.join(re.findall('[a-z0-9]+',t.lower()))

def stream(z,name,split,table='annotations'):
    with z.open('annotations/'+name+'_'+split+'2017.json') as file:
        yield from ijson.items(file,table+'.item',use_float=True)

def labels(z,split):
    names={r['id']:r['name'] for r in stream(z,'instances',split,'categories')}
    truth=defaultdict(set)
    for r in stream(z,'instances',split):
        if not r['iscrowd']:
            truth[r['image_id']].add(names[r['category_id']])
    return sorted(names.values()),truth

def validation(z,seen):
    _,truth=labels(z,'val')
    rows={}
    for r in stream(z,'captions','val'):
        i=r['image_id']
        if norm(r['caption']) in seen:continue
        if i not in rows or rows[i]['id']>r['id']:
            rows[i]=dict(id=r['id'],image=i,text=r['caption'].strip(),labels=sorted(truth[i]))
    compact=[rows[i] for i in sorted(rows)]
    Path('validation.json').write_text(json.dumps(compact,separators=(',',':'))+'\n')
    return len(compact)

def main():
    with zipfile.ZipFile('anno.zip') as z:
        names,truth=labels(z,'train')
        seen=set()
        train,cal=[],[]
        freq=Counter()
        for r in stream(z,'captions','train'):
            t=norm(r['caption'])
            seen.add(t)
            i=r['image_id']
            freq[i]+=1
            if freq[i]<=3:
                (cal if i%13==0 else train).append((t,i))
        n=validation(z,seen)
    print('train, internal calibration, validation',len(train),len(cal),n,flush=True)
    vect=CountVectorizer(lowercase=False,token_pattern=r'[a-z0-9]+',ngram_range=(1,2),
                         min_df=25,binary=True,dtype=np.float64)
    X=vect.fit_transform(t for t,_ in train)
    C=vect.transform(t for t,_ in cal)
    feats=vect.get_feature_names_out()
    model=dict(names=names,rows=len(train),calibration=len(cal),terms={},intercept=[],prevalence=[])
    scores=[]
    for k,name in enumerate(names):
        y=np.array([int(name in truth[i]) for _,i in train],np.int32)
        clf=SGDClassifier(loss='log_loss',alpha=.000003,average=True,random_state=123,
                          max_iter=10,tol=None).fit(X,y)
        beta=clf.coef_[0]
        use=np.argsort(-np.abs(beta),kind='stable')[:480]
        w=np.round(beta[use]*100).astype(int)
        for j,a in zip(use,w):
            if a:model['terms'].setdefault(str(feats[j]),[]).extend([k,int(a)])
        b=round(100*clf.intercept_[0])
        model['intercept'].append(b)
        model['prevalence'].append(round(float(y.mean()),4))
        scores.append(C[:,use]@w+b)
        if k%5==0:print(k,name,len(feats),flush=True)
    scores=np.stack(scores,1)
    Y=np.array([[name in truth[i] for name in names] for t,i in cal])
    order=np.argsort(-scores,axis=1)[:,:4]
    y=np.take_along_axis(Y,order,axis=1)
    s=np.take_along_axis(scores,order,axis=1)
    results=[]
    for threshold in range(-220,101,10):
        selected=s>=threshold
        hit=(selected&y).sum()
        results.append((float(2*hit/(selected.sum()+Y.sum())),threshold))
    f,t=max(results)
    model.update(threshold=t,calibration_F1=f)
    Path('evidence.json').write_text(json.dumps(model,separators=(',',':'))+'\n')
    print('ready',f,t,flush=True)
if __name__=='__main__':main()
