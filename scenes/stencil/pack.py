"""Package a small, fixed set of full-size drawings and traceable programs."""
from draw import *
def main():
    db=model();W=Wardrobe();atlas=Atlas();places=Places()
    with zipfile.ZipFile('examples.zip','w',zipfile.ZIP_DEFLATED) as z:
        for g,m,i in [('focus','apart',12),('focus','stencil',12),('focus','stencil',13),
                      ('focus','stencil',0),('fresh','context',48),('natural','context',0)]:
            r=read('holdout' if g=='fresh' else g)[i]
            k=f'{i:02d}-0'
            s=build(db,atlas,W,r['text'],r['seeds'][0],m)
            f=Path('examples',g+'-'+m+'-'+k+'.png')
            save_scene(s,render_one(atlas,W,places,s),f)
            assert s['sha256']==read(g+'_'+m)[k]['sha']
            assert f.read_bytes()==Path(g,m,k+'.png').read_bytes()
            for p in (f,f.with_suffix('.json')):z.write(p,p.name)
    print(Path('examples.zip').stat().st_size,'VERIFIED')
if __name__=='__main__':main()
