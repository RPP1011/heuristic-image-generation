"""Rebuild portable examples and code without neural dependencies."""
from draw import *
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
def main():
    files=['draw.py','contour.py','contour_ops.py','natural.json','holdout.json']
    with ZipFile('examples.zip','w',ZIP_DEFLATED) as z:
        e=Contour()
        for g,i in [('natural',1),('natural',6),('natural',16),('natural',40),('fresh',0),('fresh',14)]:
            q=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(q['text'],q['seeds'][0]))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_contour')[f'{i:02d}-0']['sha']
            for v in (f,f.with_suffix('.json')):z.write(v,v.name)
            files.append(str(f.with_suffix('.json')))
    with ZipFile('kit.zip','w') as z:
        def add(name,b):
            z.writestr(ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=ZIP_DEFLATED)
        for path in sorted(Path('runtime').glob('*')):
            if path.is_file() and path.name not in ('draw.py','README.txt','holdout.json','natural.json') and '-' not in path.name:
                add(path.name,path.read_bytes())
        for f in files:add(Path(f).name,Path(f).read_bytes())
        add('README.txt',b"""Contour 67
Use Python 3.10 in this directory.
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-06.json --out pair.png
python draw.py --replay natural-06.json --layer 0 --pull 0 --detail 1 --out shift.png
For new prompts add prior.zip, fields.zip, poses.zip, vectors.zip, strokes.zip and parts.zip here, still compressed.
python draw.py "A cat near a dog" --seed 27 --out pets.png
python draw.py --case 6 --out pair.png
Keep the JSON with each render for attribution.
https://github.com/RPP1011/Heuristic-Learning/tree/experiment/contour67/scenes/contour67
""")
    print('PACKED')
if __name__=='__main__':main()
