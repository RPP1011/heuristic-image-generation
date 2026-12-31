"""Extend Tailor's offline studio with a case-based interaction planner."""
import hashlib,json,zipfile
from pathlib import Path
UI="""<aside><h2>Interaction</h2>
<label>Scene plan<select id="pairMode"><option value="tandem">Tandem · joint layout</option><option value="apart">Apart · separate placement</option><option value="tailor">Tailor · original plan</option></select></label>
<label>Relative placement<input id="join" type="range" min="0" max="1" step=".01" value="1"></label>
<small id="teamResult"></small>
<small>Try riding a bicycle, sitting on a bench, holding a suitcase or standing beside one of them. Single-person prompts with one supported object are eligible. The slider interpolates from separate placement to the fitted training offset.</small>
<h2>Figure fitting</h2>"""
def main():
    with zipfile.ZipFile('../tailor/costume.zip') as z:raw=z.read('costume.html')
    assert hashlib.sha256(raw).hexdigest()=='3e15ba17ef3d07624d214507f8ab23a278dbbc2996affe854c29f6e11666337c'
    html=raw.decode()
    model=Path('model.json').read_text().strip()
    js=Path('tandem.js').read_text()
    for a,b in [
        ('Costume studio ·','Tandem studio ·'),('Costume <i>studio','Tandem <i>studio'),
        ('A man standing beside a bicycle.','A person riding a bicycle on a quiet street.'),
        ('<aside><h2>Figure fitting</h2>',UI),
        ('<option value="tailor">Tailor · joint fit','<option value="tailor" selected>Tailor · joint fit'),
        ('const engine=anchorEngine(bank);','bank.tandem='+model+';\n'+js+'\nconst engine=anchorEngine(bank);'),
        ('    const names=[...new Set(plan.objects.map(o=>o.name))];',
         """    tandemPlan(plan,bank,Number($('seed').value)>>>0,$('pairMode').value,+$('join').value,text);
    const names=[...new Set(plan.objects.map(o=>o.name))];"""),
        ('image=engine.draw(plan);tailorShow(plan);','image=engine.draw(plan);tailorShow(plan);tandemDisplay(plan);'),
        ("for(const k of ['wardrobe',","for(const k of ['pairMode','join','wardrobe',"),
        ('function reset(){',"function reset(){\n  $('join').value='1';")]:
        assert html.count(a)==1,(a,html.count(a))
        html=html.replace(a,b)
    Path('tandem.html').write_text(html)
    with zipfile.ZipFile('tandem.zip','w') as z:
        z.writestr(zipfile.ZipInfo('tandem.html',date_time=(2020,1,1,0,0,0)),html.encode(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(hashlib.sha256(html.encode()).hexdigest())
if __name__=='__main__':main()
