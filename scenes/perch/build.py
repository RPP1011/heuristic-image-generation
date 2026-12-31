"""Build a standalone offline renderer on the pinned Clarity studio."""
import hashlib,json,zipfile
from pathlib import Path
BASE='d49c6a055f6432d01e7611c7b179a4e937a13354d709ad0c4a9af7e6490e4229'
CONTROLS="""<aside><h2>Spatial relation</h2>
<label>Placement<select id="constraint"><option value="perch">Perch · follow the outline</option><option value="box">Align boxes</option><option value="off">Clarity · original layout</option></select></label>
<div class="bar"><button id="swap" type="button">Reverse roles</button><label><input type="checkbox" id="guides"> Show contacts</label></div>
<small id="binding"></small>
<small>Try “A cat sitting on a suitcase.” Reverse roles keeps both source images and the backdrop.</small>
<h2>Object structure</h2>"""
LAYOUT="""  const bound=perchFit(p,all,bank.perch);
  if(bound){
    cfg.fit.original=cfg.fit.translation;
    dx=dy=0;cfg.fit.translation=[0,0];
    all.forEach((a,i)=>{
      probes[i]=lightProbe(g,a,0,0);
      const [l,t,r,b]=a.box;
      const site=siteTerms(field,db.model[a.name],(l+r)/2048,b/1024,(r-l)/1024);
      Object.assign(cfg.layers[i],{newBox:a.box,probe:probes[i],samples:site.samples,
        eligible:p.perch.kind==='left'||i===p.perch.b,contacts:a.points.length});
    });
  }
  g.save();
  const visible=isolate(g,all,p,dx,dy);"""
def build():
    with zipfile.ZipFile('../clarity/clarity.zip') as z:data=z.read('clarity.html')
    assert hashlib.sha256(data).hexdigest()==BASE
    html=data.decode()
    js=Path('perch.js').read_text()
    model=json.dumps(json.loads(Path('model.json').read_text()),separators=(',',':'))
    for old,new in [
        ('<title>Clarity studio','<title>Perch studio'),
        ('Clarity <i>studio','Perch <i>studio'),
        ('<aside><h2>Object structure</h2>',CONTROLS),
        ("const engine=anchorEngine(bank);","bank.perch="+model+";\n"+js+"\nlet reversed=false;\nconst engine=anchorEngine(bank);"),
        ("const dx=cfg.move*result.dx,dy=cfg.move*result.dy;","let dx=cfg.move*result.dx,dy=cfg.move*result.dy;"),
        ("  g.save();\n  const visible=isolate(g,all,p,dx,dy);",LAYOUT),
        ("  all.forEach((a,i)=>{\n    if(!visible.includes(a))return;",
         """  const order=bound?[p.perch.b,p.perch.a]:all.map((_,i)=>i);
  for(const i of order){
    const a=all[i];
    if(!visible.includes(a))continue;"""),
        ("    g.drawImage(a.layer,-w/2,-w/2,w,w);g.restore();\n  });",
         """    g.drawImage(a.layer,-w/2,-w/2,w,w);g.restore();
    if(bound&&i===p.perch.b&&cfg.cast&&p.inspect.mode==='scene')
      perchShadow(g,a,cfg.cast,p.perch.contact,surface);
  }
  if(bound&&p.perch.guides&&p.inspect.mode==='scene'){
    g.save();g.lineWidth=3;
    for(const [j,k] of order.entries()){
      const [l,t,r,b]=all[k].box;
      g.strokeStyle=j?'#f55d39':'#009eac';g.strokeRect(l,t,r-l,b-t);
    }
    g.fillStyle='#ffe04b';
    for(const [x,y] of p.perch.contact)g.fillRect(x-4,y-4,9,9);
    g.restore();
  }"""),
        ("    image=engine.draw(plan);","""    plan.perch=perchIntent(plan,$('constraint').value,reversed);
    plan.perch.guides=$('guides').checked;
    image=engine.draw(plan);
    const rel=plan.perch;
    $('swap').disabled=!rel.active;$('guides').disabled=!rel.active;
    $('binding').textContent=rel.active?rel.upperOrLeft+' '+({left:'left of',above:'above',on:'on'}[rel.kind])+' '+rel.other+
      (rel.kind==='on'?' · '+rel.contact.length+' contact samples · '+rel.prior.counts[2]+' direct training pairs':'')+
      (rel.flip?' · reversed':''):(rel.mode==='off'?'Clarity layout.':'No eligible two-subject relation.');"""),
        ("for(const k of ['part','isolation','style',","$('swap').onclick=()=>{reversed=!reversed;paint()};\nfor(const k of ['guides','constraint','part','isolation','style',"),
        ('function reset(){',"function reset(){\n  reversed=false;$('guides').checked=false;"),
        ('Ordinal layers use a warped brightness rank field','Perch stores final transforms in plan.perch.fitted when active. Ordinal layers use a warped brightness rank field')]:
        assert html.count(old)==1,(old,html.count(old))
        html=html.replace(old,new)
    Path('perch.html').write_text(html)
    with zipfile.ZipFile('perch.zip','w') as z:
        z.writestr(zipfile.ZipInfo('perch.html',date_time=(2020,1,1,0,0,0)),html.encode(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(hashlib.sha256(html.encode()).hexdigest(),'perch.html')
if __name__=='__main__':build()
