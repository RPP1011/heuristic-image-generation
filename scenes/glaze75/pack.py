"""Bundle standalone CPU replay, including the minimal vector illustration option."""
from draw import *
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
def add(z,name,b):z.writestr(ZipInfo(name),b,compress_type=ZIP_DEFLATED)
def main():
    files=['draw.py','glaze.py','shader.py','materials.zip','FLUENT-LICENSE.txt','alloy.py','framing.py',
           'modes.json','natural.json','holdout.json']
    e=Glaze()
    with ZipFile('examples.zip','w') as z:
        add(z,'FLUENT-LICENSE.txt',Path('FLUENT-LICENSE.txt').read_bytes())
        for g,i in [('natural',0),('natural',6),('natural',7),('fresh',35),('fresh',43)]:
            q=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(q['text'],q['seeds'][0]))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_glaze')[f'{i:02d}-0']['sha']
            for v in [f,f.with_suffix('.json')]:add(z,v.name,v.read_bytes())
            files.append(str(f.with_suffix('.json')))
    with ZipFile('kit.zip','w') as z:
        for path in sorted(Path('runtime').glob('*')):
            if path.is_file() and path.name not in files and path.name!='README.txt' and '-' not in path.name:
                add(z,path.name,path.read_bytes())
        for f in files:add(z,Path(f).name,Path(f).read_bytes())
        add(z,'README.txt',b"""Glaze 75. Run in this folder with Python 3.10.
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py "A whale and a red balloon" --method illustration --setting coast --out sea.png
python draw.py --replay sea.json --layer 0 --replace shark --tone pink --out edit.png
python draw.py --replay natural-06.json --out pair.png
python draw.py --vocab
The illustration mode only uses the new material bank. The full planner also requires atlas.zip,
regions.zip, fields.zip, poses.zip, vectors.zip, strokes.zip and parts.zip in this directory.
Keep FLUENT-LICENSE.txt and credit information in the JSON files.
https://github.com/RPP1011/Heuristic-Learning/tree/experiment/glaze75/scenes/glaze75
""")
    print('PACKED')
if __name__=='__main__':main()
