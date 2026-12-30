"""Build a standalone studio from the verified Anchor archive and fitted ordinal fields."""
from pathlib import Path
import gzip,json,zipfile,hashlib
BASE='3dd9eb7d418c0aacb5f962b7add75c8f9184d3d784c90463c66474a5c41574af'
CONTROLS="""<aside><h2>Object structure</h2>
<label>Appearance<select id="style"><option value="transfer">Transfer color and brightness</option><option value="self">Own color scale</option><option value="chroma" selected>Clarity · chroma only</option><option value="luma">Transfer brightness only</option><option value="anchor">Anchor · original blend</option></select></label>
<div class="pair"><label>Structure<select id="shape"><option value="-1">From seed</option><option value="0">First</option><option value="1">Second</option><option value="2">Third</option></select></label>
<label>Shape mixing<input id="warp" type="range" min="0" max="1" step=".05" value="0"></label></div>
<small id="origin"></small>
<h2>Inspect an object</h2>
<label>Subject<select id="part"></select></label>
<label>View<select id="isolation"><option value="scene">Full scene</option><option value="solo">Only this subject</option><option value="bare">Remove shadows</option><option value="plain">Neutral backdrop</option><option value="one">Largest instance</option><option value="center">Center at original size</option><option value="large">Fit to 640 pixels</option></select></label>
<small>Isolation keeps the full scene’s placement and lighting estimates. The last three views use the largest instance of this subject.</small><h2>Surface and light</h2>"""

def build():
    with zipfile.ZipFile('../anchor/anchor_studio.zip') as archive:
        data=archive.read('anchor_studio.html')
    assert hashlib.sha256(data).hexdigest()==BASE
    html=data.decode()
    raw=gzip.decompress(b''.join(f.read_bytes() for f in sorted(Path('ranks').glob('*.chunk')))).decode()
    assert sum(len(v) for v in json.loads(raw).values())==112
    for old,new in [
        ('<title>Anchor studio','<title>Clarity studio'),
        ('Anchor <i>studio','Clarity <i>studio'),
        ('<aside><h2>Surface and light</h2>',CONTROLS),
        ("const engine=anchorEngine(bank);","bank.ranks="+raw+";\n"+Path('clarity.js').read_text()+"\nconst engine=anchorEngine(bank);"),
        ("  g.save();g.translate(dx,dy);\n  if(cfg.cast)all.forEach((a,i)=>{if(cfg.layers[i].eligible)",
         """  // Hold translation and probes fixed across the appearance treatments.
  all.forEach((a,i)=>{
    if(a.o.ordinal){
      const rep=anchorBounds(ordinalLayer(surface(640),a.o,bank),a.o,db.model);
      if(!rep)throw Error('Empty ordinal layer');
      Object.assign(a,rep);cfg.layers[i].newBox=a.box;
    }
  });
  g.save();
  const visible=isolate(g,all,p,dx,dy);
  g.translate(dx,dy);
  if(cfg.cast&&['scene','solo'].includes(p.inspect.mode))all.forEach((a,i)=>{if(visible.includes(a)&&cfg.layers[i].eligible)"""),
        ("    if(cfg.bounce)castLight(a,probes[i],cfg.bounce);","    if(!visible.includes(a))return;\n    if(cfg.bounce)castLight(a,probes[i],cfg.bounce);"),
        ("    if(!cfg.cast){g.shadowColor=","    if(!cfg.cast&&['scene','solo'].includes(p.inspect.mode)){g.shadowColor="),
        ("    const bg=plan.background,cl=plan.cluster;", """    const names=[...new Set(plan.objects.map(o=>o.name))];
    const part=$('part'),was=part.value;
    part.replaceChildren(...names.map(k=>new Option(k,k)));
    if(names.includes(was))part.value=was;
    const can=!!plan.integration&&!plan.background.solo&&names.length>0;
    for(const id of ['part','isolation'])$(id).disabled=!can;
    plan.inspect={mode:can?$('isolation').value:'scene',names:can?[part.value]:[]};
    if(plan.inspect.mode!=='scene')plan.integration.overlay=false;
    mapClarity(plan,bank,plan.integration?$('style').value:'anchor',+$('warp').value,+$('shape').value);
    const mapped=plan.objects.filter(o=>o.ordinal);
    $('origin').textContent=mapped.map(o=>o.name+' · structure from '+o.photo.sources[o.ordinal.index].author+(o.ordinal.color[0]===o.ordinal.index?' · own palette':' · '+({chroma:'chroma',luma:'brightness',transfer:'palette'}[plan.clarity.style])+' from '+[...new Set(o.ordinal.color.map(j=>o.photo.sources[j].author))].join(' and '))).join(' / ')||
      (plan.clarity.style==='anchor'?'Original rendering.':'No fitted photograph for this subject. The original drawing is retained.');
    $('style').disabled=!plan.integration;
    for(const id of ['warp','shape'])$(id).disabled=!mapped.length;
    const bg=plan.background,cl=plan.cluster;"""),
        ("    $('local').hidden=!target;","    $('local').hidden=!target||!!target.ordinal;"),
        ("o.photo?'base blend · '","o.ordinal?'ordinal field · '+(o.ordinal.index+1):o.photo?'base blend · '"),
        ("for(const k of ['move','cast','bounce','surfaces',","for(const k of ['part','isolation','style','warp','shape','move','cast','bounce','surfaces',"),
        ("function reset(){","function reset(){\n  $('isolation').value='scene';$('shape').value='-1';$('warp').value='0';"),
        ('Photo sources in each photo record,','Ordinal layers use a warped brightness rank field and learned color tables from the listed photographs. Photo sources in each photo record,')]:
        assert html.count(old)==1,old
        html=html.replace(old,new)
    Path('clarity.html').write_text(html)
    with zipfile.ZipFile('clarity.zip','w') as z:
        z.writestr(zipfile.ZipInfo('clarity.html',date_time=(2020,1,1,0,0,0)),html.encode(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(hashlib.sha256(html.encode()).hexdigest(),'clarity.html')
if __name__=='__main__':build()
