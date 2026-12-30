"""Test the standalone page without network access."""
import json
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

from playwright.sync_api import sync_playwright
from PIL import Image

with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
    page=browser.new_page(offline=True)
    errors=[]
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.goto(Path('vector_studio.html').resolve().as_uri())
    for width in (1280,390):
        page.set_viewport_size({'width':width,'height':920})
        page.evaluate("""async () => {
          for(const button of document.querySelectorAll('#examples button')){
            button.click();await el('canvas').decode();
            if(document.documentElement.scrollWidth>innerWidth)throw Error('overflow');
          }
        }""")
        if width==1280:
            page.locator('#examples button').first.click()
            page.evaluate("el('canvas').decode()")
            page.screenshot(path='desktop.jpg',quality=86)
    page.evaluate("""async () => {
      if(engine.names.length!==80) throw Error('vocabulary');
      for(const name of engine.names){
        choose(name,345);
        if(result.program[0].name!==name || el('error').textContent) throw Error(name);
        await el('canvas').decode();
        if(el('canvas').naturalWidth!==1024) throw Error('width');
      }
      choose('Two zebras',40983);
      let original=result.svg;
      el('slot').value=1;el('slot').onchange({target:el('slot')});
      for(const key of ['a','b','family']){
        let e=el(key);e.value=1-e.value;e.onchange();
        if(original===result.svg) throw Error(key);
      }
      el('reset').click(); if(original!==result.svg) throw Error('reset');
      el('trace').click(); if(original===result.svg) throw Error('trace');
      el('next').click();if(seed!==40984)throw Error('next');
      choose('A mystery');if(!el('error').textContent)throw Error('rejection');
      choose('a dog happily running through the grass');
      document.querySelector('#error button').click();
      if(result.program[0].name!=='dog')throw Error('suggestion');
      choose('a red bus left of a blue bird');
      if(result.program[0].box[0]>=result.program[1].box[0]) throw Error('left');
      await el('canvas').decode();
    }""")
    for key in ('png','svg','program'):
        with page.expect_download() as download:
            page.locator('#'+key).click()
        file=download.value.path()
        if key=='svg':
            root=ET.parse(file).getroot()
            assert len(json.loads(root.find('{*}metadata').text)['sources'])==4
        if key=='png':
            assert Image.open(file).size==(1024,1024)
        if key=='program':
            assert len(json.loads(file.read_text())['objects'])==2
    assert not errors,errors
    print('PASS: 80 objects, 2 viewports, edits, errors and all exports')
    browser.close()
