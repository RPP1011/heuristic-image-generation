"""Rebuild portable examples and code without neural dependencies."""
from draw import *
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
def main():
    files=['relay.py','contact86.py','folio.py','pigment.py','draw.py','stage84.py','atmosphere.py','select84.py','ground.py','mend.py','consensus.py','enact.py','motion.py','learn.py','focus.json','tailor.py','drape.py','bodyfit.py','alloy.py','framing.py','context.py','neighbors.py','fit.py','modes.json','natural.json','holdout.json']
    with ZipFile('examples.zip','w',ZIP_DEFLATED) as z:
        e=engine('relay')
        for g,i in [('focus',0),('focus',1),('focus',32),('focus',33),('focus',4),('focus',5),('fresh',4),('natural',16)]:
            q=read('holdout' if g=='fresh' else g)[i]
            p=bundle(embed(e,e.plan(q['text'],q['seeds'][0])))
            f=Path('examples',g+f'-{i:02d}.png')
            export(f,p)
            assert p['sha256']==read(g+'_relay')[f'{i:02d}-0']['sha']
            for v in (f,f.with_suffix('.json')):z.write(v,v.name)
            files.append(str(f.with_suffix('.json')))
    with ZipFile('kit.zip','w') as z:
        def add(name,b):
            z.writestr(ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=ZIP_DEFLATED)
        for path in sorted(Path('runtime').glob('*')):
            if path.is_file() and path.name not in ('draw.py','README.txt','holdout.json','natural.json') and '-' not in path.name:
                add(path.name,path.read_bytes())
        for f in files:add(Path(f).name,Path(f).read_bytes())
        add('README.txt',b"""Relay 86 / portable replay
Use Python 3.10 from this directory.
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-00.json --out scene.png
python draw.py --replay focus-00.json --interaction pose --out independent.png
python draw.py --replay focus-00.json --layer 1 --surface alloy --shape-mix .55 --out edit.png
python draw.py --replay focus-00.json --scenery-from focus-01.json --out edited.png
See the parent repository for generation from new prompts.
Photo credits are included in each JSON. Keep them with adaptations.
""")
    print('PACKED')
if __name__=='__main__':main()
