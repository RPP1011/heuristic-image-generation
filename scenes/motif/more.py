"""Keep the primary results unchanged while scoring three vector variants."""
from plan import *
import shutil
def prepare():
    dest=Path('more');(dest/'fresh').mkdir(exist_ok=True,parents=True)
    for f in ['holdout.json','sources.json','credits.json','fresh_targets.json','aesthetic.pth']:
        shutil.copyfile(f,dest/f)
    if not (dest/'cache').exists():(dest/'cache').symlink_to('../cache',target_is_directory=True)
    for key in ['time','hashes']:
        combined={m:read(m+'_'+key) for m in ['ink','press','rigid']}
        save('more/fresh_'+key,combined)
    for m,H in combined.items():
        p=dest/'fresh'/m
        if not p.exists():p.symlink_to('../../fresh/'+m,target_is_directory=True)
        assert len(H)==192
        for k,h in H.items():assert sha((p/(k+'.png')).read_bytes())==h[0]
    print('READY')
if __name__=='__main__':prepare()
