"""Verify the packaged results from the wheel_relations directory without photos."""
from pathlib import Path
import hashlib,json,numpy as np
root=Path('round2')
def load(name):
    return json.loads((root/(name+'.json')).read_text())
groups=load('../groups')
new=load('new_groups')
assert not set(sum(groups.values(),[])) & set(sum(new.values(),[]))
assert not set(load('../source_sha256').values()) & set(load('new_hashes').values())
assert len(set(load('new_hashes').values()))==300
groups.update(new)
hits=load('hits')
scores=load('scores')
assert len(hits)==len(set(i for name in scores for i in groups[name]))==1043
for name,methods in scores.items():
    for method,row in methods.items():
        h=[hits[str(i)][method] for i in groups[name]]
        assert sum(h)==row['hits'] and len(h)==row['n']
        assert abs(np.mean(h)-row['rate'])<1e-10
for name,digest in load('prediction_sha256').items():
    f='reference' if name=='base' else name+'/predictions'
    assert hashlib.sha256((root/(f+'.json')).read_bytes()).hexdigest()==digest
    assert set(load(f))==set(hits)
summary=load('inverse/summary')
assert not set(groups['discover']) & set(groups['validate'])
checked=set()
for f in ['metrics','continuous','compact']:
    data=load('inverse/'+f)
    assert data['ids']==groups['validate']
    for k,v in data['results'].items():
        assert np.shape(v)==(80,3)
        np.testing.assert_allclose(np.mean(v,axis=0),summary[k],atol=1e-9)
        checked.add(k)
assert checked==set(summary) and len(checked)==13
print('Verified 1,043 pointing records, four prediction hashes and 13 x 80 reconstruction metrics.')
