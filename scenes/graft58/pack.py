"""Export fixed benchmark cases, their programs, and source credits."""
from draw import *
def main():
    import zipfile
    out=Path('examples')
    with zipfile.ZipFile('examples.zip','w',zipfile.ZIP_DEFLATED) as z:
        for method,items in [('named',[('focus',0),('focus',1)]),('blind',[('focus',0),('natural',0)]),('graft',[('fresh',0),('natural',0)])]:
            engine=Engine(method)
            for g,i in items:
                r=read('holdout' if g=='fresh' else g)[i]
                k=f'{i:02d}-0'
                p,img=engine.plan(r['text'],r['seeds'][0])
                f=out/f'{g}-{method}-{k}.png'
                save_scene(f,p,engine.render(p,img))
                assert p['sha256']==read(g+'_'+method)[k]['sha']
                for a in (f,f.with_suffix('.json')):z.write(a,a.name)
    print(Path('examples.zip').stat().st_size,'VERIFIED')
if __name__=='__main__':main()
