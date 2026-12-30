"""Run from the extracted folder. Optional first argument is an original COCO image ID."""
from locate import *
from evaluate import merged
from hashlib import sha256
p=merged();g=load('groups')
assert sha256(Path('readout.npz').read_bytes()).hexdigest()==load('selected')['hash']
assert sum(len(x) for x in g.values())==len(set(sum(g.values(),[])))==2101
st=dict(np.load('learned.npz'))
rng=np.random.default_rng(97)
x=rng.integers(0,[992,2000],(2,M,2),dtype=np.int16)
for a,b in zip(blocks(x,st),fast(x,st)):np.testing.assert_allclose(a,b,atol=1e-6)
truth=load('verdict');m=load('metrics');d=load('details');fine=load('fine_points');fr=load('fine_results')
for split in ['cars','bikes','reserve']:
    for k,v in m[split].items():
        assert sum(truth[str(i)][k] for i in g[split])==v['hits']
    for k,v in fr[split].items():
        if k!='unreachable':assert sum(fine[str(i)][k]['hit'] for i in g[split])==v['count']
    for i in g[split]:
        a=d[str(i)]
        assert abs(sum(b[-1]+b[-2] for b in a['terms'])+a['bias']-p[str(i)]['ridge_ordered'][3])<1.e-5
print('All split, score, lookup and contribution checks passed.')
if len(sys.argv)>1:
    i=sys.argv[1]
    new=locate('photos/'+i+'.jpg')
    for k,v in new['predictions'].items():np.testing.assert_allclose(v,p[i][k],atol=1e-5)
    print('Replayed',i)
