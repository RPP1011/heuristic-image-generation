"""Compare caption-induced names against withheld LVIS synonyms. Group IDs are given."""
from graft import *
from collections import Counter
def audit():
    groups=read('names')
    vocab=read('inferred')
    official=supplied()
    ranks=read('evidence')
    claims={c:{normalize(w) for w in terms} for c,terms in groups.items()}
    matched={k:v for k,v in vocab.items() if k in claims[v]}
    touched=set(vocab.values())
    reverse={}
    for c in groups:
        aliases=[k for k,v in vocab.items() if v==c]
        reverse[c]=dict(names=groups[c],inferred=aliases,matched=sorted(set(aliases)&claims[c]))
    correct=sum(bool(v['matched']) for v in reverse.values())
    cross=[(k,c) for k,c in vocab.items() if k in official]
    rng=random.Random(1311);ids=list(groups);vals=[]
    for _ in range(2000):
        shuffled=ids.copy();rng.shuffle(shuffled)
        vals.append(sum(bool(set(reverse[c]['inferred'])&claims[dest]) for c,dest in zip(ids,shuffled)))
    chosen=read('choices')
    sizes=Counter(len(v) for v in chosen.values())
    stats=dict(groups=len(groups),regions=sum(map(len,chosen.values())),per_group=dict(sizes),
               photos=len(read('extra_sources')),given_terms=len(official),
               caption_terms=len(vocab),caption_groups=len(touched),matched_terms=len(matched),matched_groups=correct,
               terms_in_both=len(cross),agree=sum(official[k]==c for k,c in cross),
               chance_matched_groups=np.percentile(vals,[2.5,50,97.5]).tolist())
    for name,test in [('under100',lambda n:n<100),('atleast100',lambda n:n>=100)]:
        keys=[k for k in groups if test(ranks[k]['n'])]
        stats[name]=[sum(bool(reverse[k]['matched']) for k in keys),len(keys)]
    print(stats)
    save('audit',dict(stats=stats,groups=reverse))
if __name__=='__main__':audit()
