"""Rebuild portable examples and code without neural dependencies."""
from draw import *
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
def main():
    files=['paint.py','fresco.py','draw.py','alloy.py','framing.py','depth.py','modes.json','natural.json','holdout.json']
    with ZipFile('examples.zip','w',ZIP_DEFLATED) as z:
        e=Fresco('fresco')
        for g,i in [('natural',0),('natural',5),('natural',31),('fresh',3),('fresh',39),('fresh',86)]:
            q=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(q['text'],q['seeds'][0]))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_fresco')[f'{i:02d}-0']['sha']
            paint=f.with_suffix('.paint')
            from paint import png,render
            assert png(render(json.loads(paint.read_text())['levels']))==f.read_bytes()
            for v in (f,paint):z.writestr(ZipInfo(v.name),v.read_bytes(),compress_type=ZIP_DEFLATED)
            files.append(str(f.with_suffix('.json')))
    with ZipFile('kit.zip','w') as z:
        def add(name,b):
            z.writestr(ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=ZIP_DEFLATED)
        for path in sorted(Path('runtime').glob('*')):
            if path.is_file() and path.name not in files and path.name!='README.txt' and '-' not in path.name:
                add(path.name,path.read_bytes())
        for f in files:add(Path(f).name,Path(f).read_bytes())
        add('README.txt',b"""Fresco 74
Use Python 3.10 in this directory.
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-00.json --out pair.png
python draw.py --replay natural-00.json --layer 0 --surface mean --share 0.25 --out shift.png
python paint.py pair.paint --levels 2 --out coarse.png
For new prompts add atlas.zip, regions.zip, fields.zip, poses.zip, vectors.zip, strokes.zip and parts.zip here, still compressed.
python draw.py "A cat near a dog" --seed 27 --out pets.png
python draw.py --case 6 --out pair.png
Keep the JSON or .paint file with each render for attribution.
https://github.com/RPP1011/Heuristic-Learning/tree/experiment/fresco74/scenes/fresco74
""")
    print('PACKED')
if __name__=='__main__':main()
