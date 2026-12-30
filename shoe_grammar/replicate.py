"""Check exact recurrence of learned trees in two disjoint training subsets."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from grammar import learn

def signatures(rules):
    trees=list(range(8))
    for a,b,u,v,count in rules:
        left,right=trees[a],trees[b]
        # When codes change, sibling codes may order differently. Leave
        # orientation explicit, so matching here is deliberately strict.
        trees.append((left,right,u,v))
    return trees[8:]

def run(i):
    ids=np.load('masks.npz')['split']
    return learn(np.load('disks.npy')[(ids<8)&(ids%2==i)])
if __name__=='__main__':
    base=signatures(json.loads(Path('grammar.json').read_text()))
    results=[]
    with ProcessPoolExecutor(2) as pool:
        for rules in pool.map(run,[0,1]):
            sig=signatures(rules)
            match={i+8:sig.index(s)+8 for i,s in enumerate(base) if s in sig}
            print(len(match),[(i,match.get(i)) for i in (25,31,51,160,102,62,35)],flush=True)
            results.append(dict(match=match,rules=rules))
    print('shared',len(set(results[0]['match'])&set(results[1]['match'])))
    Path('replicated.json').write_text(json.dumps(results,indent=1)+'\n')
