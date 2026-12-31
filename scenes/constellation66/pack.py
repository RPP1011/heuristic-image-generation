"""Rebuild portable examples and code without neural dependencies."""
from draw import *
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
def main():
    files=['draw.py','constellation.py','layout.py','natural.json','holdout.json']
    with ZipFile('examples.zip','w',ZIP_DEFLATED) as z:
        e=Constellation()
        for g,i in [('natural',0),('natural',16),('natural',24),('natural',41),('fresh',4),('fresh',41)]:
            q=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(q['text'],q['seeds'][0]))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_guard')[f'{i:02d}-0']['sha']
            for v in (f,f.with_suffix('.json')):z.write(v,v.name)
            files.append(str(f.with_suffix('.json')))
    with ZipFile('kit.zip','w') as z:
        def add(name,b):
            z.writestr(ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=ZIP_DEFLATED)
        for path in sorted(Path('runtime').glob('*')):
            if path.is_file() and path.name not in ('draw.py','README.txt','holdout.json','natural.json') and '-' not in path.name:
                add(path.name,path.read_bytes())
        for f in files:add(Path(f).name,Path(f).read_bytes())
        add('README.txt',b"""Constellation 66
Use Python 3.10 in this directory.
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-24.json --out pair.png
python draw.py --replay natural-24.json --layer 0 --place 0.27 0.52 0.4 --out shift.png
For new prompts add layouts.zip, fields.zip, poses.zip, vectors.zip, strokes.zip and parts.zip here, still compressed.
python draw.py "A cat near a dog" --seed 27 --out pets.png
python draw.py --case 24 --out pair.png
Keep the JSON with each render for attribution.
https://github.com/RPP1011/Heuristic-Learning/tree/experiment/constellation66/scenes/constellation66
""")
    print('PACKED')
if __name__=='__main__':main()
