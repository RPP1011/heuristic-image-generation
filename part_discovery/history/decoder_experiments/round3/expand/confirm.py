"""Evaluate a separate confirmation group with frozen weights and all controls."""
from round3.expand.run import ROOT,NAMES,shell,strip_predict,weights,np,assess
from round3.shared import cases,load_case,target
from hashlib import sha256

def main():
    data=cases('confirm')
    assert not {i for i,y,x in data}&{i for s in ('discover','validate') for i,y,x in cases(s)}
    frozen=ROOT/'mask_weights.npz'
    digest=sha256(frozen.read_bytes()).hexdigest()
    bank=weights()
    out={k:[] for k in NAMES}
    for i,y,x in data:
        a=shell(load_case(i,y,x),y,x)
        for k in NAMES:out[k].append(strip_predict(a,k,bank))
    np.savez_compressed(ROOT/'confirm.npz',cases=np.array(data,dtype='i'),**out)
    assert sha256(frozen.read_bytes()).hexdigest()==digest
    print('Unchanged model SHA256',digest,flush=True)
    assess(out,[target(i)[y:y+36,x:x+36] for i,y,x in data],'confirm')
if __name__=='__main__':main()
