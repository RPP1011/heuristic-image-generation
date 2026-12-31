"""Create a self-contained CPU replay of the hydrant experiment, after installing dependencies."""
from draw import *
from relay import database
from zipfile import ZipFile,ZIP_DEFLATED
def build():
    p=fixed_plan(7,0,'phrase')
    db=database()
    ids=[s['image'] for s in p['sources']]
    p['masks']={str(i):db[str(i)] for i in ids}
    expected={}
    for mode,path in [('weave','fresh/weave'),('relay','fresh/relay'),('cut','extra/fresh/cut')]:
        expected[mode]=sha(Path(path,'07-0.png').read_bytes())
    with ZipFile('replay.zip','w',compression=ZIP_DEFLATED) as z:
        z.writestr('program.json',json.dumps(p,indent=1))
        z.writestr('expected.json',json.dumps(expected,indent=1))
        for f in ['weave.py','plan.py','acquire.py','draw.py','studio.py','studio.html','cut.py','relay.py','replay.py']:z.write(f)
        for i in ids:z.write(filename(i))
        z.writestr('README.md',"""# Weave offline replay

Install dependencies in a Python 3.10 environment and run the deterministic check.

    python -m pip install numpy==2.2.6 scipy==1.15.3 opencv-python-headless==5.1.0.95 pillow==12.3.0 requests==2.32.5
    python replay.py

Open weave.html to inspect the texture sources. To change the texture amount and its contribution to the palette, try

    python draw.py --offline --replay program.json --detail 0.6 --color 0.8 --out edit.png --studio

This kit replays one prompt. The full repository also provides the caption index and live CLI. Byte equality can vary with the underlying OpenCV build. See program.json for the original titles, authors, licenses and source URLs of the three training photos in cache. Preserve credits. Photos are cropped, quantized, warped and blended. Adaptations are released under CC BY-SA 2.0. COCO annotations used under CC BY 4.0.
""")
if __name__=='__main__':build()
