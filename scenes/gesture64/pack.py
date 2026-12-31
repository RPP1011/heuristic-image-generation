"""Bundle self-contained examples. Attach pose and photo credits."""
from draw import *
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
def main():
    files=['draw.py','actor.py','gesture.py','bundle.py','aspect.py','axis.json','natural.json','holdout.json']
    with ZipFile('examples.zip','w',ZIP_DEFLATED) as z:
        e=Bundle()
        for g,i in [('natural',0),('natural',4),('natural',12),('natural',41),('fresh',0)]:
            q=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(q['text'],q['seeds'][0]))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_bundle')[f'{i:02d}-0']['sha']
            for v in (f,f.with_suffix('.json')):z.write(v,v.name)
            files.append(str(f.with_suffix('.json')))
    with ZipFile('kit.zip','w') as z:
        def add(name,b):
            z.writestr(ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=ZIP_DEFLATED)
        for path in sorted(Path('runtime').glob('*')):
            if path.is_file() and path.name not in ('draw.py','README.txt','holdout.json','contrast.json','focus.json') and '-' not in path.name:
                add(path.name,path.read_bytes())
        for f in files:add(Path(f).name,Path(f).read_bytes())
        add('README.txt',b"""Gesture 64
Python 3.10 in this directory
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-04.json --tip wrist0 370 235 --out wave.png
For new prompts add poses.zip, vectors.zip, strokes.zip and parts.zip here, still compressed.
python draw.py "A person on a skateboard" --seed 27 --out test.png
python draw.py --case 4 --out board.png
Keep the JSON with the render for attribution.
https://github.com/RPP1011/Heuristic-Learning/tree/experiment/gesture64/scenes/gesture64
""")
    print('PACKED')
if __name__=='__main__':main()