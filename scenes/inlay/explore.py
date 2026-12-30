"""Attach evaluator predictions to the comparison gallery and enable region picking."""
from pathlib import Path
import sys,json,hashlib
PICKER="""
$('canvas').addEventListener('click',e=>{
  if(!record)return;
  const obj=record.plan.objects.find(o=>o.regions);
  if(!obj)return;
  const r=image.getBoundingClientRect(),f=obj.photo;
  const dx=(1024*(e.clientX-r.left)/r.width-obj.xy[0])*2.2/obj.scale;
  const dy=(1024*(e.clientY-r.top)/r.height-obj.xy[1])*2.2/obj.scale;
  const a=Math.cos(f.theta),b=Math.sin(f.theta);
  const x=Math.floor(64+128*(a*dx+b*dy)*(f.flip?-1:1)/(528*Math.min(1,f.ratio)));
  const y=Math.floor(64+128*(-b*dx+a*dy)/(528*Math.min(1,1/f.ratio)));
  if(x<0||y<0||x>=128||y>=128)return;
  const index=atob(bank.fields[obj.category][f.view].index),pos=128*y+x;
  if(!index.charCodeAt(pos))return;
  let n=0;
  for(let i=0;i<pos;i++)if(index.charCodeAt(i))n++;
  $('region').value=String(atob(bank.regions[obj.category][f.view].data).charCodeAt(2*n));
  $('alternate').checked=false;$('invert').checked=false;paint();
});
"""

def build():
    page=Path('inlay_study.html').read_text()
    labels={}
    for r in json.loads(Path('gray.json').read_text()):
        pair=labels.setdefault(r['method']+r['key'],[None,None])
        pair[r['side']]=[r['color'],r['gray']]
    assert len(labels)==576 and all(all(v) for v in labels.values())
    def patch(a,b):
        nonlocal page
        assert page.count(a)==1
        page=page.replace(a,b)
    patch('Choose a region to change its texture or paint.', 'Click a point on the first fitted object to choose a region. Switch its texture or toggle its paint.')
    patch('function show(){',PICKER+'const guesses='+json.dumps(labels,separators=(',',':'))+';\nfunction show(){')
    patch("    f.append(t,d,s);", """    const g=guesses[m+key];
    if(g){
      const line=q=>{s.append(document.createElement('br'),q)};
      line('Color · '+g.map(x=>x[0]).join(' / '));
      line('Grayscale · '+g.map(x=>x[1]).join(' / '));
    }
    f.append(t,d,s);""")
    patch('The first 48 are matched direction swaps.', 'The first 48 are matched direction swaps. Color and Grayscale list the evaluator’s guesses for the left and right or top and bottom halves. Each guess is chosen from 48 possible nouns.')
    page=page.replace('<title>Inlay studio','<title>Inlay lab')
    Path('inlay_lab.html').write_text(page)
    print(hashlib.sha256(page.encode()).hexdigest())

def test():
    from sample import sync_playwright,generate,shutil
    from build import packed
    with packed('archive') as f:
        hashes={k:h for h,k in (l.decode().split() for l in f.extractfile('hashes.txt'))}
    ps=json.loads(Path('prompts.json').read_text())
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('inlay_lab.html').resolve().as_uri())
        page.wait_for_function('record && record.plan')
        for i in [0,1,7,48,75,92]:
            for j,seed in enumerate(ps[i]['seeds']):
                png,_,_=generate(page,ps[i]['text'],seed,'inlay')
                assert hashlib.sha256(png).hexdigest()==hashes[f'inlay/{i:02d}-{j}.png']
        generate(page,ps[0]['text'],ps[0]['seeds'][0],'inlay')
        page.check('#overlay')
        page.locator('#canvas canvas').scroll_into_view_if_needed()
        coords=page.evaluate("""()=>{
          const obj=record.plan.objects[0],f=obj.photo,r=image.getBoundingClientRect();
          const mask=atob(bank.fields[obj.category][f.view].index);
          const map=atob(bank.regions[obj.category][f.view].data);
          let n=0;
          for(let i=0;i<mask.length;i++)if(mask.charCodeAt(i)){
            if(map.charCodeAt(2*n++)!==7)continue;
            const dx=(i%128+.5-64)*528*Math.min(1,f.ratio)/128*(f.flip?-1:1);
            const dy=((i>>7)+.5-64)*528*Math.min(1,1/f.ratio)/128;
            const cx=r.left+r.width*(obj.xy[0]+dx*obj.scale/2.2)/1024;
            const cy=r.top+r.height*(obj.xy[1]+dy*obj.scale/2.2)/1024;
            const w=r.width*obj.scale*528/2.2/1024/128;
            if(Math.abs(Math.round(cx)-cx)<.49*w*Math.min(1,f.ratio)&&Math.abs(Math.round(cy)-cy)<.49*w*Math.min(1,1/f.ratio))return [Math.round(cx),Math.round(cy)];
          }
        }""")
        page.evaluate("xy=>image.dispatchEvent(new MouseEvent('click',{bubbles:true,clientX:xy[0],clientY:xy[1]}))",coords)
        assert page.input_value('#region')=='7'
        page.click('#study')
        assert page.inner_text('#gallery').count('Grayscale')==6
        page.set_viewport_size({'width':390,'height':850})
        assert page.evaluate('document.body.scrollWidth<=390')
        b.close()
    print('12 exact PNGs, region picking, paired predictions and mobile gallery passed')

if __name__=='__main__':
    build()
    if '--test' in sys.argv:test()
