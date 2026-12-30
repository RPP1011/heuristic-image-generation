"""Exploratory axis swap on the same noun pairs and seeds, after the primary comparison."""
from pathlib import Path
import json,hashlib,gzip,shutil

def main():
    from batch import setup, sample
    from playwright.sync_api import sync_playwright
    folder=Path('axis/out/grammar')
    folder.mkdir(exist_ok=True,parents=True)
    prompts=json.loads(Path('prompts.json').read_text())
    swap={'left':'above','right':'below','above':'left','below':'right'}
    def phrase(d):return ('to the '+d+' of') if d in ('left','right') else d
    data=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        for p in prompts[:32]:
            a=p['relation']
            d=swap[a]
            text=p['text'].replace(phrase(a),phrase(d),1)
            assert text!=p['text']
            for j,seed in enumerate(p['seeds']):
                key=f"{p['index']:02d}-{j}"
                file=folder/(key+'.png')
                r=sample(page,text,seed,'grammar',file)
                data.append(dict(key=key,text=text,relation=d,expected=p['expected'],seed=seed,
                            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),program=r['program']))
        b.close()
    Path('axis.json.gz').write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
if __name__=='__main__':
    import sys
    if '--judge' in sys.argv:
        # Same frozen external detector, half the ordinary run size.
        import os,runpy
        src=Path('../forms/detect.py').read_text()
        assert 'assert len(files)==128' in src
        path=Path('axis/detect64.py')
        path.write_text(src.replace('assert len(files)==128','assert len(files)==64'))
        os.chdir('axis')
        runpy.run_path('detect64.py',run_name='__main__')
        Path('../axis_detections.json').write_bytes(Path('detections.json').read_bytes())
    else:main()
