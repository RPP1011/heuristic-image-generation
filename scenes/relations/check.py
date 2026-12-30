"""Offline UI regression check with benchmark-pixel comparison."""
from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image,ImageChops
import json
import shutil


def ready(p):
    p.wait_for_function("!document.querySelector('#png').disabled",timeout=6000)
    assert not p.inner_text('#error')


def run():
    with sync_playwright() as w:
        b=w.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        p=b.new_page(offline=True)
        errors=[]
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.set_viewport_size({'width':1280,'height':880})
        p.goto(Path('relation_studio.html').resolve().as_uri())
        print('loaded',errors)
        ready(p)
        p.screenshot(path='lab.jpg',quality=86)
        for width in [1280,390]:
            p.set_viewport_size({'width':width,'height':910})
            p.click('#studyTab')
            count=p.evaluate("""async ()=>{
              let count=0;
              for(let i=0;i<64;i++){
                el('jump').value=i;el('jump').onchange();
                for(const btn of ['a','b']){
                  el(btn).click();
                  if(document.documentElement.scrollWidth>innerWidth)throw Error('overflow '+i);
                  if(document.querySelectorAll('.pic').length!==6)throw Error('cells');
                  const key=String(i).padStart(2,'0')+'-'+j;
                  const im=new Image();im.src='data:image/webp;base64,'+data.sheets[key];
                  await im.decode();if(im.width!==1536||im.height!==256)throw Error(key);
                  count++;
                }
              }
              return count
            }""")
            assert count==128
            p.select_option('#jump','12');p.click('#a');p.click('#edit');ready(p)
            for mode in ('flat','rules','learned','plan'):
                p.select_option('#mode',mode);ready(p)
                with p.expect_download() as f:
                    p.click('#png')
                img=Image.open(f.value.path()).convert('RGB')
                original=Image.open(f'out/{mode}/12-0.png').convert('RGB')
                assert img.size==(1024,1024) and ImageChops.difference(img,original).getbbox() is None
            p.click('#boxes');p.select_option('#links select','above');ready(p)
            p.click('#links button');ready(p)
            assert p.evaluate("program.links[0].r==='above' && program.links[0].s===1")
            p.click('#restore');ready(p)
            assert p.evaluate("program.links[0].r==='inside' && program.links[0].s===0")
            p.click('#boxes')
            with p.expect_download() as f:
                p.click('#json')
            assert len(json.loads(f.value.path().read_text())['sources'])==4
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors,errors
        print('PASS: 2 widths, 128 previews, 4 pixel-identical modes, edits, reset and exports')
        b.close()


if __name__=='__main__':
    run()
