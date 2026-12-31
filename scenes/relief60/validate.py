"""Cross-check previous Single with the raster control on the current CPU."""
from contrast import Engine
from plan import read,save,sha
from mathops import encode
def main():
    e=Engine('single')
    records={}
    for g in ['focus','fresh','natural']:
        h=read(g+'_raster')
        counts=dict(checked=0,old_hash=0,pose=0)
        for p in read('holdout' if g=='fresh' else g):
            for j,seed in enumerate(p['seeds']):
                r=h[f"{p['index']:02d}-{j}"]
                if r['pose_removed']:
                    counts['pose']+=1
                    continue
                plan,im=e.plan(p['text'],seed)
                assert not plan['active']
                assert sha(encode(e.render(plan,im)))==r['sha']
                counts['checked']+=1
                counts['old_hash']+=int(r['legacy_match'])
        print(g,counts,flush=True)
        records[g]=counts
    save('validation',records)
    print('VALIDATED')
if __name__=='__main__':main()