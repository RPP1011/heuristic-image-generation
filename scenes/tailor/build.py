"""Build the portable offline editor with only Python's standard library."""
import json,gzip,hashlib,zipfile
from pathlib import Path
def check(data,expected):
    assert hashlib.sha256(data).hexdigest()==expected
    return data
def assets():
    hashes=['e91effc6a3c77e899ae79539936ec8d12aa2eb8157e3600f88ea01523f732850',
            '3370e70e2c456067d09fc8b7e494e94a9002eb39c145e4fe5b189a85011dace6']
    raw=b''.join(check(Path(f'../actors/checkpoint/m0{i}.chunk').read_bytes(),h) for i,h in enumerate(hashes))
    people=json.loads(gzip.decompress(raw))
    refs=json.loads(check(Path('../actors/actor_credits.json').read_bytes(),'ce97f4f15867ca5df049befec5eaacbe4f1892b26dffe6773e8fb69fa4dd1374'))
    for p in people:
        ref=p['ref']=refs[p['id']]
        assert ref['license'] in (4,5)
        ref['terms']='https://creativecommons.org/licenses/'+('by' if ref['license']==4 else 'by-sa')+'/2.0/'
    assert len(people)==len(refs)==94
    return json.dumps(people,separators=(',',':')).replace('<',r'\u003c')
UI="""<aside><h2>Figure fitting</h2>
<label>Appearance<select id="wardrobe"><option value="tailor">Tailor · joint fit</option><option value="whole">Whole · rigid pose</option><option value="perch">Perch · drawing</option></select></label>
<label>Joint adjustment<input type="range" min="0" max="1" value=".86" step=".01" id="bendBody"></label>
<small>Original crop at left. Gold is the planned pose. Green is the fitted source. Error uses the fitted control points, before sampling the pixels. Perch displays the unused rigid fit.</small>
<div id="fitting" style="font-size:13px"></div>
<small>Keep the JSON with exports. Figure credits and license links appear in the program. Adapted figures marked BY-SA require sharing under the same license.</small>
<h2>Spatial relation</h2>"""
BOOT="""$('credits').textContent+='\\n'+bank.wardrobe.map(x=>x.ref.title+' — '+x.ref.author+' · '+x.ref.url+' · '+x.ref.terms).join('\\n');
$('png').disabled=true;
Promise.all(bank.wardrobe.map(r=>{
  const img=r.img=new Image();img.src='data:image/webp;base64,'+r.tile;return img.decode()
})).then(()=>paint()).catch(e=>{$('error').textContent=String(e)});
</script></html>"""
def build():
    with zipfile.ZipFile('../perch/perch.zip') as z:raw=z.read('perch.html')
    html=check(raw,'e91e829367f3fc8e75655c5d9fa5301d3aab932aff59e703a75e2b36ce2a9b17').decode()
    js=Path('tailor.js').read_text()
    for a,b in [
       ('<title>Perch studio','<title>Tailor studio'),('Perch <i>studio','Tailor <i>studio'),
       ('A bicycle with a road in the background.','A man standing beside a bicycle.'),
       ('<aside><h2>Spatial relation</h2>',UI),
       ('const engine=anchorEngine(bank);','bank.wardrobe='+assets()+';\n'+js+'\nconst engine=anchorEngine(bank);'),
       ('  const visible=isolate(g,all,p,dx,dy);','  tailorApply(all,p,bank,db,surface);\n  const visible=isolate(g,all,p,dx,dy);'),
       ('    image=engine.draw(plan);',"""    plan.tailor={mode:$('wardrobe').value,bend:$('wardrobe').value==='tailor'?+$('bendBody').value:0,people:[]};
    image=engine.draw(plan);tailorShow(plan);"""),
       ("for(const k of ['guides','constraint',","for(const k of ['wardrobe','bendBody','guides','constraint',"),
       ('function reset(){',"function reset(){\n  $('bendBody').value='.86';"),
       ("const credit='Backdrop","const credit='Tailor crops and deforms the figures listed under tailor.people. See credit.terms per source. BY-SA figure adaptations shared under CC BY-SA 2.0. Backdrop"),
       ('paint();\n</script></html>',BOOT)]:
        assert html.count(a)==1,(a,html.count(a))
        html=html.replace(a,b)
    Path('tailor.html').write_text(html)
    with zipfile.ZipFile('tailor.zip','w') as z:
        z.writestr(zipfile.ZipInfo('tailor.html',date_time=(2020,1,1,0,0,0)),html.encode(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(hashlib.sha256(html.encode()).hexdigest(),'tailor.html')
if __name__=='__main__':build()
