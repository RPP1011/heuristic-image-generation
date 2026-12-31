"""Evaluation only. Compare terms to unseen group names and to validation image labels."""
from wide import *
from collections import defaultdict
import zipfile
def audit(method,positives,negatives,captions):
    engine=Wide(method);gold=read('names')
    canonical={c:set(normalize(v) for v in vs) for c,vs in gold.items()}
    claimed=engine.terms
    correct={w:c for w,c in claimed.items() if w in canonical[c]}
    evidence={}
    for i,texts in captions.items():
        found=set()
        for t in texts:
            for link in engine.rewrite(t)[1]:found.add(link['kind'][6:])
        if not found:continue
        seen=found&positives[i];absent=found&negatives[i]
        assert not (seen&absent)
        evidence[i]=[len(seen),len(absent),len(found-seen-absent)]
    total=np.sum(list(evidence.values()),axis=0).tolist()
    return dict(terms=len(claimed),exact=len(correct),groups=len(set(claimed.values())),
                named=len(set(correct.values())),validation=total,images=len(evidence),by_image=evidence)
def main():
    with zipfile.ZipFile('valid.zip') as z:d=json.load(z.open('lvis_v1_val.json'))
    neg={v['id']:set(map(str,v['neg_category_ids'])) for v in d['images']}
    pos=defaultdict(set)
    for a in d['annotations']:pos[a['image_id']].add(str(a['category_id']))
    del d
    with zipfile.ZipFile('anno.zip') as z:rows=json.load(z.open('annotations/captions_val2017.json'))['annotations']
    caps=defaultdict(list)
    for row in rows:
        if row['image_id'] in neg:caps[row['image_id']].append(row['caption'])
    output=dict(images=len(caps),captions=sum(map(len,caps.values())),methods={})
    for m in ['blind','contrast','matched','named']:
        result=output['methods'][m]=audit(m,pos,neg,caps)
        print(m,{k:v for k,v in result.items() if k!='by_image'},flush=True)
    save('vocabulary',output)
    print('AUDIT')
if __name__=='__main__':main()
