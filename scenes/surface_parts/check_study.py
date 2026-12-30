"""Verify all 64 draws, both layouts and all embedded sheets offline."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import shutil

with sync_playwright() as w:
    b=w.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    p=b.new_page(offline=True)
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.goto(Path('surface_study.html').resolve().as_uri())
    for size in [390,1280]:
        p.set_viewport_size({'width':size,'height':880})
        result=p.evaluate("""async ()=>{
          const seen=new Set();
          for(const extra of [true,false]){
            el('extra').checked=extra;el('extra').onchange();
            for(let i=0;i<32;i++){
              el('jump').value=i;el('jump').onchange();
              for(const s of ['a','b']){
                el(s).click();
                const k=plans[2*i+Number(s==='b')].key;
                if(document.documentElement.scrollWidth>innerWidth)throw Error('overflow '+k);
                if(document.querySelectorAll('.frame').length!==(extra?5:3))throw Error('cell count');
                if(!seen.has(k)){
                  const im=new Image();im.src='data:image/webp;base64,'+sheets[k];
                  await im.decode();if(im.width!==1600||im.height!==320)throw Error('size');
                  seen.add(k);
                }
              }
            }
          }
          el('next').click();if(index!==0)throw Error('wrap');
          return seen.size;
        }""")
        assert result==64 and not errors,errors
    print('PASS: 64 decoded sheets at both widths and both layouts')
    b.close()
