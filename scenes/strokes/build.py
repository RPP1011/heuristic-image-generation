"""Build the restricted generator, an extended edition and the benchmark viewer."""
from pathlib import Path
import base64,json,gzip,tarfile,io,sys
def cat(folder,stem=''):
    return b''.join(f.read_bytes() for f in sorted(Path(folder).glob(stem+'*.chunk')))
def read(stem):
    return json.loads(gzip.decompress(cat('checkpoint',stem)))
def packed(folder):
    return tarfile.open(fileobj=io.BytesIO(cat(folder)))
def main():
    bank=read('base')
    bank.update(read('words'))
    assert len(bank['arcs'])==96 and len(bank['programs'])==321
    assert set(bank['alphabetClasses']).issubset(bank['programs'])
    assert all(d in bank['programs'] for row in bank['lookup'].values() for d,s in row)
    template=Path('viewer.html.in').read_text().replace('/*ENGINE*/',Path('strokes.js').read_text())
    def write(name):
        payload=json.dumps(bank,separators=(',',':')).replace('<',r'\u003c')
        Path(name+'.html').write_text(template.replace('/*BANK*/',payload))
    write('stroke_studio')
    bank['extra']=read('extra')
    assert not set(bank['programs']).intersection(bank['extra']) and len(bank['extra'])==24
    write('stroke_extended')
    if '--studio-only' in sys.argv:return
    bank['prompts']=json.loads(Path('prompts.json').read_text())
    with packed('archive') as a:
        bank['scores']=json.load(a.extractfile('scores.json'))
        bank['credits']=json.load(a.extractfile('prior_credits.json'))
    with packed('previews') as a:
        bank['strips']={Path(m.name).stem:base64.b64encode(a.extractfile(m).read()).decode() for m in a}
    assert len(bank['strips'])==192 and len(bank['scores'])==1152
    write('stroke_study')
if __name__=='__main__':main()
