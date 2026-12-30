"""Build the offline generator and the study from the adjacent strokes checkpoint."""
from pathlib import Path
import base64,json,gzip,tarfile,io,sys
def cat(folder,stem=''):
    return b''.join(f.read_bytes() for f in sorted(Path(folder).glob(stem+'*.chunk')))
def read(stem):
    return json.loads(gzip.decompress(cat('../strokes/checkpoint',stem)))
def packed(folder):
    return tarfile.open(fileobj=io.BytesIO(cat(folder)))
def engine():
    js=Path('../strokes/strokes.js').read_text()
    # Expose literal donors and allow a distinct stroke color on added parts.
    for old,new in [
        ('return c;\n  }\n  function draw(p)', 'return finishLayer(c,o,plan,path);\n  }\n  function draw(p)'),
        ('=parse(text,mode);','=opts.parsed||parse(text,mode);'),
        ("o.ink:'#192938'","o.ink:(o.lineInk||'#192938')"),
        ('return {run,draw,parse};','return {run,draw,parse,colors};')]:
        assert js.count(old)==1
        js=js.replace(old,new)
    return js+'\n'+Path('../assembly/assembly.js').read_text()+'\n'+Path('clay.js').read_text()
def main():
    bank=read('base')
    bank.update(read('words'))
    assert len(bank['arcs'])==96 and len(bank['programs'])==321
    assert set(bank['alphabetClasses']).issubset(bank['programs'])
    assert all(d in bank['programs'] for row in bank['lookup'].values() for d,s in row)
    template=Path('viewer.html.in').read_text().replace('/*ENGINE*/',engine())
    def write(name):
        payload=json.dumps(bank,separators=(',',':')).replace('<',r'\u003c')
        Path(name+'.html').write_text(template.replace('/*BANK*/',payload))
    bank['parts']=json.loads(Path('../assembly/parts.json').read_text())
    bank['extra']=read('extra')
    assert not set(bank['programs']).intersection(bank['extra']) and len(bank['extra'])==24
    write('clay_studio')
    if '--studio-only' in sys.argv:return
    bank['prompts']=json.loads(Path('prompts.json').read_text())
    with packed('archive') as a:
        bank['scores']=json.load(a.extractfile('scores.json'))
    with packed('previews') as a:
        bank['strips']={Path(m.name).stem:base64.b64encode(a.extractfile(m).read()).decode() for m in a}
    assert len(bank['strips'])==288 and len(bank['scores'])==1728
    write('clay_study')
if __name__=='__main__':main()
