"""Rebuild portable examples and code without neural dependencies."""
from draw import *
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
def main():
    files=['draw.py','lexicon.py','fit.py','selective.py','focus.json','tree.json','terms.json','WORDNET-LICENSE.txt','natural.json','holdout.json']
    with ZipFile('examples.zip','w',ZIP_DEFLATED) as z:
        z.write('WORDNET-LICENSE.txt')
        e=Lexicon()
        for g,i in [('natural',19),('fresh',19),('fresh',23),('fresh',56),('focus',1),('focus',28)]:
            q=read('holdout' if g=='fresh' else g)[i]
            p=embed(e,e.plan(q['text'],q['seeds'][0]))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_lexicon')[f'{i:02d}-0']['sha']
            for v in (f,f.with_suffix('.json')):z.write(v,v.name)
            files.append(str(f.with_suffix('.json')))
    with ZipFile('kit.zip','w') as z:
        def add(name,b):
            z.writestr(ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=ZIP_DEFLATED)
        for path in sorted(Path('runtime').glob('*')):
            if path.is_file() and path.name not in ('draw.py','README.txt','holdout.json','natural.json') and '-' not in path.name:
                add(path.name,path.read_bytes())
        for f in files:add(Path(f).name,Path(f).read_bytes())
        add('README.txt',b"""Lexicon 68
Use Python 3.10 in this directory.
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-28.json --out pair.png
python draw.py --replay focus-28.json --layer 0 --tone blue --out shift.png
For new prompts add fields.zip, poses.zip, vectors.zip, strokes.zip and parts.zip here, still compressed.
python draw.py "A poodle beside a fireplug" --seed 27 --out pets.png
python draw.py --group focus --case 1 --out pair.png
Keep the JSON with each render for attribution. WordNet 3.0 terms in WORDNET-LICENSE.txt.
https://github.com/RPP1011/Heuristic-Learning/tree/experiment/lexicon68/scenes/lexicon68
""")
    print('PACKED')
if __name__=='__main__':main()
