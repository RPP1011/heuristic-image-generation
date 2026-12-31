"""Mine paths through object classes with no joint training frame, without inspecting generated images."""
import zipfile,json,random,itertools
from collections import Counter,defaultdict
from pathlib import Path
from plan import read
def sample():
    with zipfile.ZipFile('anno.zip') as z:
        data=json.load(z.open('annotations/instances_train2017.json'))
    # Exclude triples even if they occur only in tiny boxes or crowd labels.
    whole=defaultdict(set)
    for q in data['annotations']:whole[q['image_id']].add(q['category_id'])
    triples={t for row in whole.values() for t in itertools.combinations(sorted(row),3)}
    del data
    with zipfile.ZipFile('layouts.zip') as z:d=json.loads(z.read('layout.json'))
    labels={int(c):w for c,w in d['names'].items()}
    pairs=Counter()
    for _,b,_ in d['rows']:
        pairs.update(itertools.combinations(sorted({v[0] for v in b}),2))
    paths=[]
    for triple in itertools.combinations(sorted(labels),3):
        if triple in triples:continue
        support=[pairs[t] for t in itertools.combinations(triple,2)]
        if sorted(support)[1]>=25:paths.append((triple,support))
    rng=random.Random(662023)
    rng.shuffle(paths)
    out=[];count=Counter()
    used={p['text'].lower() for name in ['natural','holdout'] for p in read(name)}
    def phrase(n):
        if n in ('skis','scissors'):return 'a pair of '+n
        return ('an ' if n[0] in 'aeiou' else 'a ')+n
    for triple,support in paths:
        if max(count[k] for k in triple)>=7:continue
        names=[labels[k] for k in triple]
        rng.shuffle(names)
        a,b,c=map(phrase,names)
        t=rng.choice([f'A photograph of {a}, {b} and {c}.',f'There is {a} with {b} and {c}.',
                      f'In the same scene are {a}, {b} and {c}.',f'I can see {a}, {b} and {c}.'])
        if t.lower() in used:continue
        count.update(triple)
        out.append(dict(index=len(out),text=t,pair=names,edges={labels[i]+' / '+labels[j]:pairs[i,j] for i,j in itertools.combinations(triple,2)},seeds=[rng.randrange(2**31) for _ in range(2)]))
        if len(out)==48:break
    assert len(out)==48
    Path('focus.json').write_text(json.dumps(out,indent=1)+'\n')
    print('UNSEEN',len(paths),len(count))
if __name__=='__main__':sample()
