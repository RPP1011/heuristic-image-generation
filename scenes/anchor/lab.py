"""Supplemental browser renderer for the texture experiment."""
import json,gzip,sys
from pathlib import Path
from build import cat
def build(study):
    d=gzip.decompress(cat('detail')).decode()
    assert len(json.loads(d))==160
    name='anchor_study.html' if study else 'anchor_studio.html'
    html=Path(name).read_text()
    for old,new in [
        ('<title>Anchor studio','<title>Anchor lab'),
        ('Anchor <i>studio','Anchor <i>lab'),
        ('<div id="lighting">','''<section id="fine"><label><input type="checkbox" style="width:auto;display:inline" id="literal"> Prefer named objects over associations</label><label>Background texture<select id="detailMode"><option value="base">Low resolution</option><option value="aligned" selected>Aligned detail</option><option value="shift">Wrong donor control</option></select></label><label>Detail strength<input id="detailAmount" type="range" min="0" max="2" step=".05" value="1"></label><small id="note">Loading masked texture data…</small></section><div id="lighting">'''),
        ('function parse(text,mode){',"""function parse(text,mode,strict=false){
    if(!strict && document.getElementById('literal').checked){
      const direct=parse(text,mode,true);
      if(direct.items.length)return direct;
    }"""),
        ('else if(useWords&&candidates){','else if(!strict&&useWords&&candidates){'),
        ('function paintSetting(',Path('weave.js').read_text()+'\nfunction paintSetting('),
        ('  g.drawImage(canvas,0,0,1024,1024);',"""  const detail=plan.detail;
  const field=detail&&detail.mode!=='base'&&detail.amount?addDetail(canvas,p,detail.amount,detail.mode==='shift',surface):canvas;
  g.drawImage(field,0,0,1024,1024);"""),
        ('    const bg=plan.background,cl=plan.cluster;',"""    plan.literal=$('literal').checked;
    plan.detail={mode:$('detailMode').value,amount:+$('detailAmount').value};
    const bg=plan.background,cl=plan.cluster;"""),
        ("function reset(){","function reset(){\n  $('detailAmount').value='1';"),
        ("for(const k of ['move','cast','bounce','surfaces',","for(const k of ['literal','detailMode','detailAmount','move','cast','bounce','surfaces',"),
        ("$('seed').value=p.seeds[j];tab(false);","$('seed').value=p.seeds[j];$('literal').checked=false;$('detailMode').value='base';tab(false);"),
        ('paint();\n</script></html>',"""$('live').inert=true;
loadDetail("""+d+""").then(()=>{
  $('live').inert=false;$('note').textContent='The benchmark uses the low-resolution setting. Compare the same scene with aligned detail or detail from another donor.';paint();
}).catch(err=>{$('note').textContent=String(err);$('detailMode').value='base';$('live').inert=false;paint()});
</script></html>""")]:
        assert html.count(old)==1,old
        html=html.replace(old,new)
    Path('anchor_lab.html' if study else 'detail_studio.html').write_text(html)
if __name__=='__main__':build('--studio-only' not in sys.argv)
