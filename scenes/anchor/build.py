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
    assert js.count('for(const o of p.objects){')==1
    js=js.replace('for(const o of p.objects){','if(p.background)paintSetting(g,p,bank,surface);if(p.integration&&!p.background?.solo)integrate(g,p,surface,raster,bank);else for(const o of (p.background?.solo?[]:p.objects)){')
    # Expose literal donors and allow a distinct stroke color on added parts.
    for old,new in [
        ('function raster(o,plan){','function raster(o,plan){if(o.regions)return regionLayer(surface(640),surface(128),o,plan,bank);if(o.photo)return photoLayer(surface(640),surface(128),o,plan,bank.fields);if(o.lines)return drawInk(surface(640),o,plan);if(o.shapes)return cutLayer(surface(640),o,plan);if(o.kind==="actor")return figure(surface(640),o,plan);'),
        ('return c;\n  }\n  function draw(p)', 'return finishLayer(c,o,plan,path);\n  }\n  function draw(p)'),
        ('=parse(text,mode);','=opts.parsed||parse(text,mode);'),
        ("o.ink:'#192938'","o.ink:(o.lineInk||'#192938')"),
        ('return {run,draw,parse};','return {run,draw,parse,colors};')]:
        assert js.count(old)==1
        js=js.replace(old,new)
    return js+'\n'+Path('../assembly/assembly.js').read_text()+'\n'+Path('../clay/clay.js').read_text()+'\n'+Path('../clay/people.js').read_text()+'\n'+Path('../grip/grip.js').read_text()+'\n'+Path('../ink/ink.js').read_text()+'\n'+Path('../syntax/syntax.js').read_text()+'\n'+Path('../fusion/fusion.js').read_text()+'\n'+Path('../inlay/inlay.js').read_text()+'\n'+Path('../habitat/habitat.js').read_text()+'\n'+Path('../gather/gather.js').read_text()+'\n'+Path('anchor.js').read_text()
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
    bank['poses']=json.loads(Path('../clay/poses.json').read_text())
    bank['rules']=json.loads(Path('../grip/rules.json').read_text())
    bank['outlines']=json.loads(gzip.decompress(cat('../grip/outlines')))
    bank['atlas']=json.loads(gzip.decompress(cat('../ink/atlas')))
    bank['layout']=json.loads(Path('../syntax/layout.json').read_text())
    bank['fields']=json.loads(gzip.decompress(cat('../fusion/fields')))
    bank['regions']=json.loads(gzip.decompress(cat('../inlay/regions')))
    bank['surfaces']=json.loads(gzip.decompress(Path('surfaces.json.gz').read_bytes()))
    bank['groups']=json.loads(Path('../gather/groups.json').read_text())
    bank['places']=json.loads(gzip.decompress(cat('../habitat/plates')))
    assert len(bank['atlas'])==345
    assert len(bank['outlines'])==len(bank['poses'])==2400
    write('anchor_studio')
    if '--studio-only' in sys.argv:return
    bank['prompts']=json.loads(Path('prompts.json').read_text())
    with packed('archive') as a:
        bank['scores']=json.load(a.extractfile('scores.json'))
    with packed('previews') as a:
        bank['strips']={Path(m.name).stem:base64.b64encode(a.extractfile(m).read()).decode() for m in a}
    assert len(bank['strips'])==192 and len(bank['scores'])==1152
    write('anchor_study')
if __name__=='__main__':main()
