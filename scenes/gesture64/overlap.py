"""Compare each prompt to individual captions in the pose atlas before pooling terms."""
import json,zipfile
from collections import defaultdict
from plan import read,save,tokens
from gesture import atlas
from manifest import METHODS
def main():
    ids={p[0] for p in atlas().poses}
    with zipfile.ZipFile('anno.zip') as z:train=json.load(z.open('annotations/captions_train2017.json'))['annotations']
    corpus={p['id']:(p['image_id'],set(tokens(p['caption']))) for p in train if p['image_id'] in ids}
    index=defaultdict(list)
    for i,(_,words) in corpus.items():
        for w in sorted(words):index[w].append(i)
    output={}
    for g in ['natural','fresh']:
        ps=read('natural' if g=='natural' else 'holdout')
        assert not {p.get('image') for p in ps}&ids
        scores=read(g+'_scores')+read(g+'_aspect_scores')
        similarity=[]
        for p in ps:
            words=set(tokens(p['text']))
            candidates={i for w in words for i in index[w]}
            def score(i):
                other=corpus[i][1]
                return len(words&other)/len(words|other)
            best=max(candidates,key=lambda i:(score(i),-i)) if candidates else None
            similarity.append(dict(closest=best,score=round(score(best),5) if best is not None else 0.))
        clean={i for i,s in enumerate(similarity) if s['score']<.8}
        hits={m:sum(r['rank']==1 for r in scores if r['method']==m and int(r['key'][:2]) in clean)
              for m in [*METHODS,'aspect']}
        print(g,2*len(clean),hits)
        output[g]=dict(per_prompt=similarity,remaining_images=2*len(clean),hits=hits)
    save('overlap',output)
    print('OVERLAP')
if __name__=='__main__':main()