"""Rank known shapes by shared WordNet noun ancestry. No word vectors or models."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json,hashlib,re,zipfile
from prompts import HELD
from fit import save

def main():
    manifest=json.loads(Path('data_hashes.json').read_text())
    path=Path('drawings/wordnet.zip')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['wordnet']
    with zipfile.ZipFile(path) as z:
        notice=z.read('wordnet/LICENSE').decode()
        def tokens(k):
            for line in z.read('wordnet/'+k).decode().splitlines():
                if line and not line[0].isspace():yield line.partition('|')[0].split()
        lex={int(r[0]):r[1] for r in tokens('lexnames')}
        ids={r[0].replace('_',' '):list(map(int,r[-int(r[2]):])) for r in tokens('index.noun')}
        parent={};category={}
        for r in tokens('data.noun'):
            i=int(r[0]);p=4+2*int(r[3],16)
            category[i]=lex[int(r[1])]
            parent[i]=tuple(int(r[j+1]) for j in range(p+1,p+1+4*int(r[p]),4) if r[j] in {'@','@i'})
    @lru_cache(None)
    def depth(i):return 1+max((depth(a) for a in parent[i]),default=-1)
    @lru_cache(None)
    def ancestors(i):
        if depth(i)<4:return frozenset()
        return frozenset([i]).union(*(ancestors(a) for a in parent[i]))
    known=set(manifest['vectors'])-set(HELD)
    index=defaultdict(list)
    for name in sorted(known):
        for j,s in enumerate(ids.get(name.lower(),[])[:3]):
            for a in ancestors(s):index[a].append((name,j,depth(s)))
    lookup={}
    for word in sorted(ids):
        if word in known or not re.fullmatch('[a-z]+(?: [a-z]+){0,2}',word) or len(word)<3:continue
        ranks={}
        for j,s in enumerate(ids[word][:2]):
            if category[s] not in {'noun.animal','noun.artifact','noun.body','noun.food','noun.plant',
                                    'noun.object','noun.phenomenon','noun.shape','noun.substance'}:continue
            for a in ancestors(s):
                for donor,k,d in index.get(a,[]):
                    score=2*depth(a)/max(1,depth(s)+d)-.055*(k+j)
                    if score>=.54:ranks[donor]=max(score,ranks.get(donor,0))
        if ranks:
            keys=sorted(ranks,key=lambda v:(-ranks[v],v))[:3]
            lookup[word]=[[v,round(ranks[v],3)] for v in keys]
    assert not {v[0] for hits in lookup.values() for v in hits}.intersection(HELD)
    save('words',dict(lookup=lookup,wordnetLicense=notice))
    print(len(lookup),'nouns')
    Path('WORDNET_LICENSE').write_text(notice)
if __name__=='__main__':main()
