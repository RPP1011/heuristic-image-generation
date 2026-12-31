"""Render and verify the follow-up against the existing Print plans."""
from etch import Etcher
from trial import trial
from plan import read,save,sha
from pathlib import Path
import os
def main():
    d=Path('extra');d.mkdir(exist_ok=True)
    for name in ['holdout.json','natural.json','focus.json','fresh_targets.json','fresh','natural','focus']:
        dest=d/name
        if not dest.is_symlink():dest.symlink_to('../'+name)
    for g in ['fresh','focus','natural']:
        trial(g,'etch',Etcher())
        rows=read(g+'_etch')
        orig=read(g+'_print')
        assert set(rows)==set(orig)
        H={}
        for k,v in rows.items():
            assert v['layers']==orig[k]['layers'] and v['seed']==orig[k]['seed']
            b=Path(g,'etch',k+'.png').read_bytes()
            assert sha(b)==v['sha'] and b[16:24]==(1024).to_bytes(4,'big')*2
            H[k]=[v['sha'],0]
        save('extra/'+g+'_hashes',dict(etch=H))
    print('EXTRA')
if __name__=='__main__':main()