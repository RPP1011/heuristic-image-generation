"""Rebuild portable examples and code without neural dependencies."""
from draw import *
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
def main():
    files=['draw.py','alloy.py','framing.py','weave.py','modes.json','natural.json','holdout.json']
    with ZipFile('examples.zip','w',ZIP_DEFLATED) as z:
        e=Weave('weave')
        for g,i in [('natural',2),('natural',11),('natural',22),('natural',38),('fresh',16),('fresh',63)]:
            q=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(q['text'],q['seeds'][0]))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_weave')[f'{i:02d}-0']['sha']
            for v in (f,f.with_suffix('.json')):z.write(v,v.name)
            files.append(str(f.with_suffix('.json')))
    with ZipFile('kit.zip','w') as z:
        def add(name,b):
            z.writestr(ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=ZIP_DEFLATED)
        for path in sorted(Path('runtime').glob('*')):
            if path.is_file() and path.name not in ('draw.py','README.txt','holdout.json','natural.json') and '-' not in path.name:
                add(path.name,path.read_bytes())
        for f in files:add(Path(f).name,Path(f).read_bytes())
        add('README.txt',b"""Weave 77 / portable replay
Use Python 3.10 from this directory.
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-02.json --out scene.png
python draw.py --replay natural-02.json --layer 0 --axis 0 1.5 --mode pool --out edit.png
See the parent repository for generation from new prompts.
Photo credits are included in each JSON. Keep them with adaptations.
""")
    print('PACKED')
if __name__=='__main__':main()
