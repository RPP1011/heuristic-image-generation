"""Add a visual explanation of the scene bank and the paired test to the study."""
from pathlib import Path
import sys,json

HTML="""<section id="provenance">
<h2 id="topic"></h2><small id="evidence"></small>
<div id="donors"></div><small id="usage"></small>
<details><summary>Which words point to this setting?</summary>
<p id="terms"></p><small>Scores are smoothed associations in training captions. A direct match adds 9 points. Choose another setting to inspect its sources.</small>
</details></section>"""
CSS="""
#provenance,#paired{margin-top:16px;border:1px solid #d9d9cf;background:#fbfaf6;padding:15px;border-radius:10px}
#donors{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin:14px 0 8px}
#donors canvas{width:100%;display:block;border-radius:5px}
#donors small{font-variant-numeric:tabular-nums}
#terms{line-height:2.1;overflow-wrap:anywhere}
#compare .other{margin-top:10px}
@media(max-width:480px){#donors{grid-template-columns:1fr 1fr}}
"""
JS="""
function provenance(bg){
  $('provenance').hidden=!bg;
  if(!bg)return;
  const f=bank.places[bg.name];
  $('topic').textContent='Inside the '+bg.name+' setting';
  $('evidence').textContent=f.n.toLocaleString('en-US')+' training images matched this label. Four masked photos supply the tiles.';
  $('donors').replaceChildren(...f.examples.map((ex,i)=>{
    const fig=document.createElement('figure'),c=document.createElement('canvas'),t=document.createElement('small');
    c.width=c.height=120;
    const g=c.getContext('2d'),rgba=g.createImageData(120,120),rgb=fieldRGB(ex);
    for(let k=0;k<14400;k++){
      rgba.data.set(rgb.subarray(3*k,3*k+3),4*k);
      rgba.data[4*k+3]=255;
    }
    g.putImageData(rgba,0,0);
    const n=bg.tiles.filter(q=>q===i).length;
    t.textContent='No. '+(i+1)+' · '+n+' tiles';
    c.title=ex.source.title+' by '+ex.source.author;
    fig.append(c,t);return fig;
  }));
  $('usage').textContent='Sources before blending. '+(bg.flip?'The completed scene is mirrored. ':'')+'Turn on “Map the four photo sources” to see the tile assignments.';
  $('terms').textContent=Object.entries(f.tokens).slice(0,24).map(([w,v])=>w+' '+v.toFixed(2)).join(' · ');
}
function paired(key){
  const p=bank.prompts[index];
  $('paired').hidden=index>=48;
  if(index>=48)return;
  const b=soloData[key],row=bank.scores.find(r=>r.method==='habitat'&&r.key===key);
  $('pred').textContent='With foreground, CLIP chose “'+row.guess.join('” and “')+'”. With the foreground removed, it chose “'+b.guess.join('” and “')+'”. Each choice uses 24 labels.';
  $('swap').textContent='Switch to '+bank.prompts[index^1].place;
  $('swap').onclick=()=>{index^=1;show()};
}
"""
def build():
    text=Path('habitat_study.html').read_text()
    data={x['key']:{'guess':x['guess']} for x in json.loads(Path('audit.json').read_text())}
    for old,new in [
        ('</style>',CSS+'</style>'),
        ('<details><summary>Drawing program',HTML+'<details><summary>Drawing program'),
        ('<div id="gallery"></div>','<div id="paired" hidden><h2>Same subject and seed</h2><small id="pred"></small><button class="other" id="swap"></button></div><div id="gallery"></div>'),
        ('function paint(){','const soloData='+json.dumps(data)+';'+JS+'function paint(){'),
        ('record={text,mode,plan,credit};','provenance(plan.background);record={text,mode,plan,credit};'),
        ("$('gallery').replaceChildren();","paired(key);$('gallery').replaceChildren();")]:
        assert text.count(old)==1,old
        text=text.replace(old,new)
    Path('habitat_lab.html').write_text(text)

def test():
    import shutil
    from playwright.sync_api import sync_playwright
    from sample import generate
    from build import packed
    import hashlib
    with packed('archive') as a:
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':850})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(Path('habitat_lab.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        for n in range(1,41):
            page.select_option('#place',index=n)
            assert page.locator('#donors canvas').count()==4
            assert page.evaluate("document.body.scrollWidth<=390 && record.plan.background.name===document.getElementById('place').value")
        page.click('#study')
        page.click('#b')
        page.click('#swap')
        assert page.input_value('#cases')=='1'
        assert page.evaluate("document.body.scrollWidth<=390")
        page.click('#edit')
        p=json.loads(Path('prompts.json').read_text())[1]
        png,_,_=generate(page,p['text'],p['seeds'][1],'habitat')
        assert hashlib.sha256(png).hexdigest()==hashes['habitat/01-1.png']
        page.click('#study')
        page.select_option('#cases','48')
        assert not page.is_visible('#paired')
        assert not errors,errors
        b.close()
    print('40 settings, paired navigation, narrow viewport and exact replay passed')

if __name__=='__main__':
    build()
    if '--test' in sys.argv:test()
