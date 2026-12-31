"""Add the seam bank and edit controls to the pinned Clarity studio."""
import json,gzip,zipfile,hashlib
from pathlib import Path
BASE='d49c6a055f6432d01e7611c7b179a4e937a13354d709ad0c4a9af7e6490e4229'
CONTROLS="""<aside><h2>Assemble a subject</h2>
<label>Structure source<select id="join"><option value="chroma">Clarity · one source</option><option value="straight">Straight cut · two</option><option value="splice" selected>Fitted cut · two</option><option value="triple">Fitted cuts · three</option></select></label>
<label>Display<select id="donorMap"><option value="0">Normal</option><option value="1">Source map</option></select></label>
<small id="ownership"></small>
<small>Shares count foreground cells before posing. Source colors in photo order are orange, teal and violet. The map keeps scene lighting.</small>
<h2>Object structure</h2>"""
def build():
    with zipfile.ZipFile('../clarity/clarity.zip') as z:data=z.read('clarity.html')
    assert hashlib.sha256(data).hexdigest()==BASE
    html=data.decode()
    raw=gzip.decompress(Path('cuts.json.gz').read_bytes()).decode()
    assert sum(len(v) for v in json.loads(raw).values())==112
    for old,new in [
        ('<title>Clarity studio','<title>Splice studio'),
        ('Clarity <i>studio','Splice <i>studio'),
        ('<aside><h2>Object structure</h2>',CONTROLS),
        ("const engine=anchorEngine(bank);","bank.cuts="+raw+";\n"+Path('splice.js').read_text()+"\nconst engine=anchorEngine(bank);"),
        ("    const mapped=plan.objects.filter(o=>o.ordinal);",
         "    mapCuts(plan,bank,$('join').value,$('donorMap').value==='1');\n    const mapped=plan.objects.filter(o=>o.ordinal);"),
        ('const q=o.ordinal,field=atob(bank.ranks[o.category][o.photo.view][q.index].field);',
         '''const q=o.ordinal,fields=bank.ranks[o.category][o.photo.view];
  const [field,labels]=q.join?assemble(fields,q.join):[atob(fields[q.index].field),null];'''),
        ('const rgb=table[code];','const rgb=q.join?.show?swatches[labels[h+(p&1)+(p>>1)*128]]:table[code];'),
        ("for(const k of ['part','isolation','style',","for(const k of ['join','donorMap','part','isolation','style',"),
        ('function reset(){',"function reset(){\n  $('join').value='splice';$('donorMap').value='0';"),
        ("' · structure from '","' · primary scale from '"),
        ('Ordinal layers use a warped brightness rank field','Ordinal layers may combine multiple masked rank fields along fitted seams. They use a warped brightness rank field')]:
        assert html.count(old)==1,old
        html=html.replace(old,new)
    Path('splice.html').write_text(html)
    with zipfile.ZipFile('splice.zip','w') as z:
        z.writestr(zipfile.ZipInfo('splice.html',date_time=(2020,1,1,0,0,0)),html.encode(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(hashlib.sha256(html.encode()).hexdigest(),'splice.html')
if __name__=='__main__':build()
