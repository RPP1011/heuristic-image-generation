"""Rebuild portable examples and code without neural dependencies."""
from draw import *
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
def main():
    files=['draw.py','vista.py','paintfield.py','field.py','words.py','natural.json','holdout.json']
    with ZipFile('examples.zip','w',ZIP_DEFLATED) as z:
        e=Vista()
        for g,i in [('natural',0),('natural',12),('natural',24),('natural',36),('fresh',0),('fresh',21)]:
            q=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(q['text'],q['seeds'][0]))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_vista')[f'{i:02d}-0']['sha']
            for v in (f,f.with_suffix('.json')):z.write(v,v.name)
            files.append(str(f.with_suffix('.json')))
    with ZipFile('kit.zip','w') as z:
        def add(name,b):
            z.writestr(ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=ZIP_DEFLATED)
        for path in sorted(Path('runtime').glob('*')):
            if path.is_file() and path.name not in ('draw.py','README.txt','holdout.json','natural.json') and '-' not in path.name:
                add(path.name,path.read_bytes())
        for f in files:add(Path(f).name,Path(f).read_bytes())
        add('README.txt',b"""Vista 65
Use Python 3.10 in this directory.
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-24.json --out snow.png
python draw.py --replay natural-24.json --horizon 0.1 --out shift.png
For new prompts add fields.zip, poses.zip, vectors.zip, strokes.zip and parts.zip here, still compressed.
python draw.py "A mountain" --seed 27 --out ridge.png
python draw.py --case 24 --out snow.png
Keep the JSON with each render for attribution.
https://github.com/RPP1011/Heuristic-Learning/tree/experiment/vista65/scenes/vista65
""")
    print('PACKED')
if __name__=='__main__':main()
