"""Package an offline Cast editor on the pinned Perch renderer."""
from pathlib import Path
import json,hashlib,zipfile
BASE='e91e829367f3fc8e75655c5d9fa5301d3aab932aff59e703a75e2b36ce2a9b17'
CONTROLS="""<aside><h2>Subject selection</h2>
<label>Rule<select id="policy"><option value="cast">Cast · shape and prompt</option><option value="quality">Shape only</option><option value="best">Highest score</option><option value="perch">Perch · original choice</option></select></label>
<label>Override source<select id="fixedSource"><option value="-1">Automatic</option>""" + ''.join(f'<option value="{i}">View {i//3+1} · source {i%3+1}</option>' for i in range(6)) + """</select></label>
<small id="castNote"></small><details><summary>Compare six candidates</summary><div id="candidates"></div></details>
<small>The layout and guides use the original outlines. Changing source can break contact. The original palette and structure controls follow below.</small>
<h2>Spatial relation</h2>"""
def build():
    with zipfile.ZipFile('../perch/perch.zip') as z:data=z.read('perch.html')
    assert hashlib.sha256(data).hexdigest()==BASE
    html=data.decode()
    js=Path('cast.js').read_text()
    model=Path('model.json').read_text().strip()
    assert len(json.loads(model)['groups'])==56
    for old,new in [
        ('<title>Perch studio','<title>Cast studio'),
        ('Perch <i>studio','Cast <i>studio'),
        ('<aside><h2>Spatial relation</h2>',CONTROLS),
        ('const engine=anchorEngine(bank);','bank.cast='+model+';\n'+js+'\nconst engine=anchorEngine(bank);'),
        ('  const visible=isolate(g,all,p,dx,dy);','  assignCast(all,p,bank,db,surface);\n  const visible=isolate(g,all,p,dx,dy);'),
        ('    image=engine.draw(plan);',"""    plan.cast={mode:$('policy').value,fixed:+$('fixedSource').value,layers:[]};
    image=engine.draw(plan);
    showCast(plan,bank);"""),
        ("for(const k of ['guides','constraint',","for(const k of ['policy','fixedSource','guides','constraint',"),
        ('function reset(){',"function reset(){\n  $('fixedSource').value='-1';"),
        ('Perch stores final transforms','Cast stores selected photographs, scores and replacement transforms in plan.cast.layers. Perch stores original transforms')]:
        assert html.count(old)==1,(old,html.count(old))
        html=html.replace(old,new)
    Path('cast.html').write_text(html)
    with zipfile.ZipFile('cast.zip','w') as z:
        z.writestr(zipfile.ZipInfo('cast.html',date_time=(2020,1,1,0,0,0)),html.encode(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(hashlib.sha256(html.encode()).hexdigest(),'cast.html')
if __name__=='__main__':build()
