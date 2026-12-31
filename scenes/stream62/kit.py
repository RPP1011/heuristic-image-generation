"""Assemble a small code-only runtime with credits and portable scene examples."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
files=['draw.py','stream.py','stage.py','flow.py','catalog.json','../parts61/parts.py','../parts61/cut.py','../parts61/whole.py','../relief60/relief.py','../relief60/etch.py','selected.json','sources.json','extra_sources.json','names.json',
       'holdout.json','focus.json','../graft58/graft.py','../pivot57/pivot.py',
       '../stencil/warp.py','../stencil/stencil.py','../stencil/surround.py','../splice55/splice.py',
       '../splice55/compose.py','../motif/plan.py','../motif/motif.py','../motif/mathops.py','../motif/scenery.py']
def main():
    with ZipFile('kit.zip','w') as z:
        def add(name,b):
            z.writestr(ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=ZIP_DEFLATED)
        for file in files:add(Path(file).name,Path(file).read_bytes())
        with ZipFile('examples.zip') as src:
            for file in src.namelist():
                if file.endswith('.json'):add(file,src.read(file))
        add('README.txt',b"""Stream 62
In a terminal in this folder, use Python 3.10.
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay guided-focus-00.json --layer 0 --tone blue --out blue.png

To plan new prompts, place parts.zip, vectors.zip and strokes.zip here. Leave them compressed.
python draw.py "A red lifesaver to the left of a gray chair" --method stage --out test.png
python draw.py --case 0 --method guided --out ink.png
python draw.py --replay ink.json --layer 0 --strength 0 --out edit.png
Keep the JSON beside any shared render for attribution. See the experiment at
https://github.com/RPP1011/Heuristic-Learning/tree/experiment/stream62/scenes/stream62
""")
if __name__=='__main__':main()