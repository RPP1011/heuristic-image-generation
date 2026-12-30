"""Fit log span and center offsets with class means and inspectable word weights."""
import json, re, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import ijson
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge

ALIASES={
    'person':'people man men woman women kid kids boy boys girl girls child children player players skier skiers',
    'airplane':'airplanes plane planes jet jets aircraft', 'car':'cars taxi taxis',
    'bicycle':'bike bikes', 'motorcycle':'motorbike motorcycles',
    'boat':'ship ships sailboat sailboats', 'couch':'sofa sofas', 'tv':'television',
    'dining table':'table tables', 'potted plant':'plant plants', 'cell phone':'phone phones cellphone',
    'sports ball':'ball balls', 'bus':'buses', 'sheep':'lamb lambs', 'cow':'cattle cows',
    'traffic light':'stoplight stoplights', 'backpack':'rucksack', 'bench':'benches'
}

def rows(split):
    suffix=split+'2017.json'
    with zipfile.ZipFile('anno.zip') as z:
        data=json.loads(z.read('annotations/captions_'+suffix))
        images={r['id']:(r['width'],r['height']) for r in data['images']}
        path='annotations/instances_'+suffix
        with z.open(path) as f:
            names={r['id']:r['name'] for r in ijson.items(f,'categories.item')}
        boxes=defaultdict(dict)
        with z.open(path) as f:
            for r in ijson.items(f,'annotations.item',use_float=True):
                if r['iscrowd']:continue
                k=r['image_id']
                W,H=images[k]
                x,y,w,h=r['bbox']
                n=names[r['category_id']]
                if min(w,h)<3 or boxes[k].get(n,(0,))[0]>=w*h:continue
                boxes[k][n]=(w*h,np.log(max(w/W,h/H)),(x+w*.5)/W,(y+h*.5)/H)
    lookup={}
    for n in names.values():
        for a in [n,n+'s',*ALIASES.get(n,'').split()]:
            lookup[a]=n
    for r in data['annotations']:
        k=r['image_id']
        words=re.findall('[a-z0-9]+',r['caption'].lower())
        seen=set()
        for i,w in enumerate(words):
            n=lookup.get(' '.join(words[i:i+2]),lookup.get(w))
            if n in seen or n not in boxes[k]:continue
            seen.add(n)
            yield k,n,r['caption'],boxes[k][n][1:]

def main():
    ids,names,texts,Y=zip(*rows('train'))
    Y=np.array(Y)
    name_array=np.array(names)
    prior={n:Y[name_array==n].mean(0) for n in sorted(set(names))}
    offsets=np.stack([prior[n] for n in names])
    print(len(names),'caption-category rows',len(prior),'classes')
    vec=CountVectorizer(token_pattern=r'(?u)[a-z0-9]+',binary=True,ngram_range=(1,2),min_df=65,dtype=np.float64)
    X=vec.fit_transform(texts)
    reg=Ridge(alpha=150,solver='lsqr',tol=1e-6,max_iter=160).fit(X,Y-offsets)
    feat=vec.get_feature_names_out()
    counts=X.sum(axis=0).A1.astype(int)
    terms={k:[int(c),*np.round(v,6).tolist()] for k,c,v in zip(feat,counts,reg.coef_.T)}
    model=dict(base={n:r.round(6).tolist() for n,r in prior.items()},
        globalMean=Y.mean(0).round(6).tolist(),intercept=reg.intercept_.round(6).tolist(),terms=terms)
    Path('framing.json').write_text(json.dumps(model,separators=(',',':'))+'\n')
    print('vocabulary',len(feat))
    val=list(rows('val'))
    excluded={p['image'] for p in json.loads(Path('prompts.json').read_text()) if 'image' in p}
    vi,vn,vt,vy=zip(*(r for r in val if r[0] not in excluded))
    assert not set(ids)&set(vi)
    v=np.array(vy)
    baseline=np.stack([model['base'][n] for n in vn])
    C=np.stack([terms[k][1:] for k in feat])
    pred=baseline+vec.transform(vt)@C+model['intercept']
    def measure(a):
        e=np.abs(a-v)
        e[:,0]=np.abs(np.exp(a[:,0]).clip(.08,.965)-np.exp(v[:,0]))
        return e.mean(0).tolist()
    result=dict(train_images=len(set(ids)),train_rows=len(ids),categories=len(prior),terms=len(terms),
        validation_images=len(set(vi)),validation_rows=len(vn),excluded=len(excluded),
        mae_columns=['span','x','y'],class_only=measure(baseline),caption=measure(pred))
    print(result)
    Path('validation.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
