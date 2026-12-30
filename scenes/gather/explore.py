"""Build the editable group lab and embed the layer measurements for the paired draws."""
from pathlib import Path
import sys,json

CONTROLS="""<section id="motion" hidden>
<div class="pair"><label>Adjust member<select id="item"></select></label>
<label>Relative size<input type="range" id="resize" min=".45" max="1.6" step=".01" value="1"></label>
<button type="button" id="undo">Restore positions</button></div>
<small id="where" aria-live="polite"></small>
<small>Drag a member on the image or focus the image and use the arrow keys. Use Shift for larger steps. The PNG and program include your edits. Changing a generation setting starts a new layout.</small>
</section>"""
CSS="""#motion,#toggleBox{padding:14px;background:#fbfaf6;border:1px solid #d9d9cf;border-radius:10px;margin-top:14px}
#motion small{margin-top:8px}#canvas{position:relative}
#canvas.adjust{touch-action:none;cursor:move}#canvas:focus-visible{outline:3px solid #ba5136}
#canvas.adjust:after{content:"";pointer-events:none;position:absolute;left:var(--u);top:var(--v);width:12px;height:12px;background:#174858;border:2px solid white;border-radius:50%;box-shadow:0 0 0 1px #174858;transform:translate(-50%,-50%)}"""
JS="""
const board=$('canvas');
let original=[],drag=null;
const members=()=>record.plan.objects.filter(o=>o.member!=null).sort((a,b)=>a.member-b.member);
const selected=()=>members()[+$('item').value];
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
function locate(){
  const o=selected();
  if(!o)return;
  $('resize').value=o.scale/original[o.member].scale;
  $('where').textContent='Member '+(o.member+1)+' · center ('+o.xy.map(Math.round).join(', ')+') · size '+Math.round(100*+$('resize').value)+'%';
  board.style.setProperty('--u',o.xy[0]*100/1024+'%');
  board.style.setProperty('--v',o.xy[1]*100/1024+'%');
}
function syncMoves(){
  const show=!!record.plan.cluster&&!record.plan.background.solo;
  $('motion').hidden=!show;board.classList.toggle('adjust',show);board.tabIndex=show?0:-1;
  drag=null;if(!show)return;
  board.setAttribute('aria-label','Adjust the selected group member with arrow keys');
  original=members().map(o=>({xy:o.xy.slice(),scale:o.scale}));
  $('item').replaceChildren(...members().map(o=>new Option((o.member+1)+' · '+o.name,o.member)));
  locate();
}
function commitMove(){
  record.plan.adjustments=members().map(o=>({member:o.member,original:original[o.member],xy:o.xy.slice(),scale:o.scale}));
  image=engine.draw(record.plan);
  board.replaceChildren(image);
  $('trace').textContent=JSON.stringify(record,null,2);
  locate();
}
$('item').onchange=locate;
$('undo').onclick=()=>{
  for(const o of members()){o.xy=original[o.member].xy.slice();o.scale=original[o.member].scale}
  commitMove();delete record.plan.adjustments;$('trace').textContent=JSON.stringify(record,null,2);
};
$('resize').oninput=()=>{
  const o=selected();o.scale=original[o.member].scale*+$('resize').value;commitMove();
};
function position(e){
  const r=board.getBoundingClientRect();
  return [(e.clientX-r.left)*1024/r.width,(e.clientY-r.top)*1024/r.height];
}
board.onpointerdown=e=>{
  if($('motion').hidden||e.button!==0)return;
  const [x,y]=position(e);
  const dist=o=>Math.hypot(x-o.xy[0],y-o.xy[1]);
  const o=members().sort((a,b)=>dist(a)-dist(b))[0];
  $('item').value=o.member;
  drag={id:e.pointerId,offset:[x-o.xy[0],y-o.xy[1]]};
  board.setPointerCapture(e.pointerId);locate();board.focus({preventScroll:true});
};
board.onpointermove=e=>{
  if(!drag||e.pointerId!==drag.id)return;
  const o=selected(),pt=position(e);
  o.xy=pt.map((v,k)=>clamp(v-drag.offset[k],0,1024));locate();
};
board.onpointerup=board.onpointercancel=board.onlostpointercapture=e=>{
  if(!drag||e.pointerId!==drag.id)return;
  drag=null;commitMove();
};
board.onkeydown=e=>{
  const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
  if(!delta||$('motion').hidden)return;
  e.preventDefault();const o=selected();
  o.xy=o.xy.map((v,k)=>clamp(v+delta[k]*(e.shiftKey?32:4),0,1024));commitMove();
};
function toggleCount(){
  $('toggleBox').hidden=index>=48;
  if(index>=48)return;
  $('toggle').textContent='Same seed · '+bank.prompts[index^1].text;
  $('toggle').onclick=()=>{index^=1;show()};
}
"""
def build():
    data=json.loads(Path('visible.json').read_text())
    vis={r['method']+r['key']:round(100*min(v/max(t,1) for _,t,v in r['layers'])) for r in data}
    text=Path('gather_study.html').read_text()
    for old,new in [
        ('const engine=gatherEngine(bank);',Path('repair.js').read_text()+Path('focus.js').read_text()+'const engine=focusEngine(bank);'),
        ('<option value="habitat">Habitat','<option value="focus">Close framing</option><option value="repair">Repair missing groups only</option><option value="habitat">Habitat'),
        ('[cl.before,cl.points]', '[cl.before,cl.close||cl.points]'),
        ('After separation','Final layout'),
        ('</style>',CSS+'</style>'),
        ('<details><summary>Drawing program',CONTROLS+'<details><summary>Drawing program'),
        ('<div id="gallery"></div>','<div id="toggleBox" hidden><button id="toggle"></button><small>Visibility shows how much of the most occluded layer remains after compositing. A caption win means CLIP preferred this count over the paired count.</small></div><div id="gallery"></div>'),
        ('function paint(){','const vis='+json.dumps(vis)+';'+JS+'function paint(){'),
        ('record={text,mode,plan,credit};','record={text,mode,plan,credit};syncMoves();'),
        ("$('gallery').replaceChildren();","toggleCount();$('gallery').replaceChildren();"),
        ('f.append(t,d,s);',"""if(index<48){
          const row=bank.scores.find(v=>v.method===m&&v.key===key);
          s.textContent+=' · '+(row.caption_pair?'Caption win':'Caption miss')+(m==='reference'?'':' · Visibility '+vis[m+key]+'%');
        }f.append(t,d,s);"""),
        ('The renderer places up to five subjects','The group operator places two to six members')]:
        assert text.count(old)==1,old
        text=text.replace(old,new)
    Path('gather_lab.html').write_text(text)

def test():
    import shutil,hashlib
    from playwright.sync_api import sync_playwright
    from build import packed
    from sample import generate
    with packed('archive') as a:
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':850})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(Path('gather_lab.html').resolve().as_uri())
        page.wait_for_function("record && !document.getElementById('png').disabled")
        page.click('#study');page.click('#b');page.click('#toggle')
        assert page.input_value('#cases')=='1'
        assert page.evaluate("document.body.scrollWidth<=390")
        page.click('#edit')
        p=json.loads(Path('prompts.json').read_text())[1]
        png,_,_=generate(page,p['text'],p['seeds'][1],'gather')
        assert hashlib.sha256(png).hexdigest()==hashes['gather/01-1.png']
        assert page.evaluate("document.body.scrollWidth<=390")
        before=page.evaluate('image.toDataURL()')
        page.select_option('#item','1')
        page.focus('#canvas');page.keyboard.press('ArrowRight')
        assert page.evaluate('image.toDataURL()')!=before
        assert page.evaluate('selected().xy[0]-original[1].xy[0]')==4
        page.click('#undo')
        assert page.evaluate('image.toDataURL()')==before
        page.locator('#canvas').scroll_into_view_if_needed()
        box=page.locator('#canvas').bounding_box()
        page.mouse.move(box['x']+130,box['y']+130);page.mouse.down()
        page.mouse.move(box['x']+156,box['y']+110);page.mouse.up()
        assert page.evaluate('image.toDataURL()')!=before
        page.click('#undo')
        assert page.evaluate('image.toDataURL()')==before
        page.focus('#resize');page.keyboard.press('ArrowRight')
        assert page.evaluate('image.toDataURL()')!=before
        page.click('#reset');assert page.evaluate('image.toDataURL()')==before
        page.select_option('#mode','focus')
        assert page.evaluate('record.plan.cluster.close.length===4')
        page.select_option('#mode','repair')
        assert page.evaluate("record.plan.mode==='habitat'")
        page.click('#study');page.select_option('#cases','48')
        assert not page.is_visible('#toggle')
        assert not errors,errors
        b.close()
    print('Paired navigation, 390px width, drag, resize, keyboard, reset and exact replay passed')

if __name__=='__main__':
    build()
    if '--test' in sys.argv:test()
