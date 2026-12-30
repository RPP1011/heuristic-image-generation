"""Check the browser sampler by comparing identical synthetic inputs and random textures."""
from core import *
import subprocess
source=Path('template.html').read_text().split('<script>')[1].split('</script>')[0]
import viewer
state=json.loads(Path('run/history.json').read_text())
db=dict(bank=viewer.unpack('run/bank.npz'),models=[viewer.unpack('run/'+state['active'][str(c)]) for c in range(6)])
source=source.split('const seed=')[0].replace('__WEIGHTS__',json.dumps(db))
source=source.replace('let z=[rng.g(),rng.g(),rng.g(),rng.g()];','let z=[rng.g(),rng.g(),rng.g(),rng.g()]; randoms.push(...z);')
source+="""
for(let c=0;c<6;c++){
 m=db.models[c];rank=m.scale.length/m.prob.length;dim=m.mean.length/m.prob.length
 for(let s of [123,777,1709]){
  var randoms=[]
  let [k,v]=init(s);let {out}=sample(s,k,v);
  process.stdout.write(Buffer.from(Float32Array.from([k,...v,...randoms,...out]).buffer))
 }
}
"""
blob=subprocess.run(['node'],input=source.encode(),capture_output=True,check=True).stdout
raw=np.frombuffer(blob,dtype='f')
e=[]
for c,m in enumerate(models):
 for j in range(3):
    k=int(raw[0]);d=m['axes'].shape[1];z=raw[1:1+d];noise=raw[1+d:5121+d]
    ref=raw[5121+d:5121+d+12288];raw=raw[5121+d+12288:]
    sim=render(c,k,z[None],noise[None]).ravel()
    e.append(abs(sim-ref))
assert not len(raw)
print('mean, max, 8-bit differences >1:',np.mean(e),np.max(e),np.sum(np.asarray(e)>1/255))
assert np.mean(e)<1e-4
