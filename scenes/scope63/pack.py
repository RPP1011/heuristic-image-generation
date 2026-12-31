"""Package replay programs and the Python runtime in a portable kit."""
from draw import *
from zipfile import ZipInfo,ZipFile,ZIP_DEFLATED
def main():
    files=['draw.py','scope.py','links.py','contact.py','space.py','geometry.json','contrast.json']
    with ZipFile('examples.zip','w',ZIP_DEFLATED) as z:
        e=Scope('link')
        for g,i in [('contrast',0),('contrast',32),('contrast',48),('fresh',37)]:
            row=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(row['text'],row['seeds'][0]))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_link')[f'{i:02d}-0']['sha']
            for v in (f,f.with_suffix('.json')):z.write(v,v.name)
            files.append(str(f.with_suffix('.json')))
    with ZipFile('kit.zip','w') as z:
        def add(name,b):
            z.writestr(ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=ZIP_DEFLATED)
        for path in sorted(Path('runtime').glob('*')):
            if path.is_file() and path.name not in ('draw.py','README.txt') and '-' not in path.name:
                add(path.name,path.read_bytes())
        for f in files:add(Path(f).name,Path(f).read_bytes())
        add('README.txt',b"""Scope 63
Python 3.10 in this directory
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay contrast-32.json --mix 0.5 --out half.png
python draw.py --replay contrast-00.json --layer 0 --tone blue --out edit.png

To plan new prompts add vectors.zip, strokes.zip and parts.zip here, still compressed.
python draw.py "A cat on a couch" --method link --out cat.png
python draw.py --group contrast --case 32 --out bike.png
Keep the JSON with the render for source attribution.
https://github.com/RPP1011/Heuristic-Learning/tree/experiment/scope63/scenes/scope63
""")
    print('PACKED')
if __name__=='__main__':main()