import argparse,json,hashlib
from fit import *
from score import *
from prepare import CLASSES

def load_data(c):
    with np.load(f'set{c}.npz') as z:
        counts=z['counts'].tolist()
        rgb=tensor(z['rgb']).permute(0,3,1,2)/255
        return (*rgb.split(counts),(tensor(z['fields']),tensor(z['high'])),counts)

def make_bank(path):
    if path.exists():return read(path)
    t.manual_seed(951)
    blocks=[]
    for c in range(len(CLASSES)):
        train=load_data(c)[0]
        blocks.append(train[:320])
    bank=dictionary(t.cat(blocks))
    save(path,bank)
    return bank

def spec(i):
    plan=[(1,16,.0,0.,5.),(5,12,.85,.25,5.),(10,16,1.,.55,5.),
          (16,12,1.,.9,6.),(18,24,1.25,.65,6.),(24,20,1.25,.95,6.),
          (32,16,1.2,.85,7.),(24,28,1.35,.75,6.),(12,24,.9,.4,4.)]
    plan.extend([(10,16,1,.75,8.),(16,16,1.12,.8,9.),(24,16,1.15,.7,10.),
                 (16,24,1.25,.8,8.),(20,24,1.12,.55,9.),(24,20,1.2,.95,8.),
                 (28,18,1.25,.75,10.),(32,22,1.1,.75,11.)])
    if i<len(plan):return plan[i]
    rng=np.random.default_rng(i+1242)
    return (int(rng.integers(10,34)),int(rng.integers(12,30)),round(rng.uniform(.85,1.5),2),
            round(rng.uniform(.35,1.1),2),round(rng.uniform(7,12),2))

def accept(old,new):
    return bool(np.isfinite(new) and new<old-1e-6)

def atomic_json(p,state):
    tmp=p.with_suffix(".new")
    tmp.write_text(json.dumps(state,indent=2,allow_nan=False))
    os.replace(tmp,p)

def train(folder,rounds):
    folder.mkdir(parents=True,exist_ok=True)
    bank=make_bank(folder/'bank.npz')
    statepath=folder/'history.json'
    fingerprint=hashlib.sha256()
    for f in [folder/'bank.npz']+[Path(f'set{c}.npz') for c in range(len(CLASSES))]:
        with np.load(f) as z:
            for key in sorted(z.files): fingerprint.update(z[key].tobytes())
    signature=fingerprint.hexdigest()
    if statepath.exists():
        state=json.loads(statepath.read_text())
        if state['data']!=signature: raise ValueError('Data or dictionary changed, start a fresh directory')
    else:
        state={'data':signature,'active':{},'history':[]}
    ref=[]
    for c in range(len(CLASSES)):
        _,v,_,_,counts=load_data(c)
        ref.append(quantiles(v,93))
    def score(m,c):
        if any(not t.isfinite(v).all() for v in m.values()):return np.inf
        return measure(sample(m,bank,384,2026+c),ref[c],93)
    comparison=[score(read(folder/state['active'][str(c)]),c) if str(c) in state['active'] else np.inf for c in range(len(CLASSES))]
    start=len(state['history'])
    best=state['history'][-1]['best'].copy() if start else comparison.copy()
    for i in range(start,start+rounds+(start==0)):
        k,r,g,n,e=spec(i)
        row={'round':i,'settings':[k,r,g,n,e],'score':[],'accepted':[]}
        for c in range(len(CLASSES)):
            t.manual_seed(800+i*10+c)
            fields=load_data(c)[3]
            m=fit((fields[0],None) if i<9 else fields,k,r)
            m["params"]=tensor([g,n,e])
            val=score(m,c)
            row["score"].append(val if np.isfinite(val) else None)
            if accept(min(best[c],comparison[c]),val):
                file=f'c{c}_r{i:04d}.npz'
                save(folder/file,m)
                state["active"][str(c)]=file
                row["accepted"].append(c)
                best[c]=comparison[c]=val
        row["best"]=best.copy()
        state['history'].append(row)
        atomic_json(statepath,state)
        print(i,row['accepted'],np.mean(best),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('run'))
    p.add_argument('--rounds',type=int,default=16)
    args=p.parse_args()
    train(args.out,args.rounds)
