"""Check every stroke, its fit support, and the training vocabularies in the packed model."""
from build import read
from prompts import HELD,SEEN
from pathlib import Path
from collections import Counter
import json
def main():
    db=read('base');words=read('words');extra=read('extra')
    categories=set(json.loads(Path('data_hashes.json').read_text())['vectors'])
    assert set(db['alphabetClasses'])==categories-set(HELD+SEEN)
    assert set(db['programs'])==categories-set(HELD)
    assert set(extra)==set(HELD)
    assert all(d in db['programs'] for row in words['lookup'].values() for d,_ in row)
    assert words['wordnetLicense']==Path('WORDNET_LICENSE').read_text()
    assert len(db['arcs'])==96 and all(len(c)==6 for c in db['arcs'])
    sources=[set() for _ in db['arcs']]
    counts=Counter()
    stats={}
    for group,names in [('alphabet',db['alphabetClasses']),('seen',SEEN),('held',HELD)]:
        programs=0;votes=Counter();freq=Counter()
        for name in names:
            for model in (extra if group=='held' else db['programs'])[name]:
                assert len(set(model['fit']))==11 and all(0<=v<192 for v in model['fit'])
                programs+=1
                for st in model['strokes']:
                    assert len(st)>=6 and len(st)%3==0 and 1<=st[2]<=11
                    votes[st[2]]+=1
                    for k in st[5::3]:
                        assert 0<=k<96
                        if group=='alphabet':sources[k].add(name)
                        counts[k]+=1;freq[k]+=1
        stats[group]=dict(layouts=programs,strokes=sum(votes.values()),anchor_only=votes[1],
            commands=sum(freq.values()),distinct=len(freq),shared=sum(v for k,v in freq.items() if len(sources[k])>=2))
    stats['arc_uses']=[dict(id=i,classes=len(sources[i]),commands=counts[i]) for i in range(96)]
    Path('audit.json').write_text(json.dumps(stats,indent=2)+'\n')
    for k in ['alphabet','seen','held']:print(k,stats[k])
if __name__=='__main__':main()
