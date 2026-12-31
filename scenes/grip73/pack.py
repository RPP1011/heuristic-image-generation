"""Rebuild portable examples and code without neural dependencies."""
from draw import *
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
def main():
    files=['draw.py','grip.py','fit.py','landmarks.py','rules.json','alloy.py','framing.py','depth.py','modes.json','natural.json','holdout.json']
    with ZipFile('examples.zip','w',ZIP_DEFLATED) as z:
        e=Grip()
        for g,i in [('natural',0),('natural',2),('natural',24),('natural',32),('natural',36),('natural',41)]:
            q=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(q['text'],q['seeds'][0]))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_grip')[f'{i:02d}-0']['sha']
            for v in (f,f.with_suffix('.json')):z.write(v,v.name)
            files.append(str(f.with_suffix('.json')))
    with ZipFile('kit.zip','w') as z:
        def add(name,b):
            z.writestr(ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=ZIP_DEFLATED)
        for path in sorted(Path('runtime').glob('*')):
            if path.is_file() and path.name not in ('draw.py','README.txt','holdout.json','natural.json') and '-' not in path.name:
                add(path.name,path.read_bytes())
        for f in files:add(Path(f).name,Path(f).read_bytes())
        add('README.txt',b"""Grip 73
Use Python 3.10 in this directory.
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-02.json --out bear.png
python draw.py --replay natural-02.json --attach hand --side 1 --out swap.png
python draw.py --replay natural-24.json --attach foot --reframe --out ride.png
python draw.py --replay natural-24.json --attach none --out baseline.png
For new prompts add atlas.zip, regions.zip, fields.zip, poses.zip, vectors.zip, strokes.zip and parts.zip, still compressed.
python draw.py "A woman holding a tennis racket" --seed 27 --out racket.png
Keep each image with its JSON attribution and recipe.
https://github.com/RPP1011/Heuristic-Learning/tree/experiment/grip73/scenes/grip73
""")
    print('PACKED')
if __name__=='__main__':main()
