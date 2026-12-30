"""Extend the frozen study with a live luma rendering and panel classification results."""
from pathlib import Path
from tint import ORIGINAL,REPLACE,JS
import json,sys,hashlib

def build():
    src=Path('fusion_study.html').read_text()
    def change(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    change('Each 1024 px image is reduced to 256 px.', 'The six archived previews are reduced from 1024 px to 256 px.')
    change('function photoLayer(',JS+'function photoLayer(')
    change(ORIGINAL,"p.mode==='tone'?"+REPLACE+":"+ORIGINAL)
    change("if(!['compose','mask','mean','natural','fusion'].includes(mode))",
           "if(mode==='tone'){const q=run(text,seed,'fusion',opts);q.mode=mode;return q}\n    if(!['compose','mask','mean','natural','fusion'].includes(mode))")
    change('<option value="fusion">Fusion</option>', '<option value="fusion">Fusion</option><option value="tone">Luma tint</option>')
    change('Fusion applies your requested colors.', 'Fusion applies your requested colors. Luma tint keeps the original brightness and some of the original color.')
    change('#canvas canvas,.tile','#canvas canvas,#gallery canvas,.tile')
    change('<div id="gallery"></div>','''<div id="gallery"></div>
    <p id="audit">Panel labels are the evaluator’s best guesses among 48 nouns, in reading order. A color pass checks two separated regions of red and blue. The luma variant is a live follow-up tested after reviewing the other results.</p>''')
    records={}
    for r in json.loads(Path('attribution.json').read_text()):
        pair=records.setdefault(r['method']+r['key'],[None,None])
        pair[r['side']]=r['prediction']
    tint={r['key']:r for r in json.loads(Path('tint.json').read_text())}
    blob=json.dumps([records,tint],separators=(',',':'))
    change('function show(){','const [labels,tintTests]='+blob+';\nfunction show(){')
    change('    f.append(t,d,s);$(\'gallery\').append(f);\n  }',"""
    if(labels[m+key]){
      const score=bank.scores.find(v=>v.method===m&&v.key===key);
      s.textContent+=' · '+labels[m+key].join(' / ')+' · color '+(score.color_pass?'pass':'fail');
    }
    f.append(t,d,s);$('gallery').append(f);
  }
  $('audit').hidden=!tintTests[key];
  if(tintTests[key]){
    const f=document.createElement('figure'),t=document.createElement('figcaption'),s=document.createElement('small');
    t.textContent='Luma tint · follow-up';
    const score=tintTests[key];
    s.textContent=(score.exact?'Both nouns correct':'At least one noun missed')+' · color '+(score.color_pass?'pass':'fail');
    const plan=engine.run(p.text,p.seeds[j],'tone',{strength:1,light:225,depth:1,width:5.8,variation:1,outline:false});
    f.append(t,engine.draw(plan),s);$('gallery').append(f);
  }""")
    Path('fusion_lab.html').write_text(src)
    print(hashlib.sha256(src.encode()).hexdigest())

def test():
    from sample import sync_playwright,generate,shutil,base64
    tested=json.loads(Path('tint.json').read_text())
    ps=json.loads(Path('prompts.json').read_text())
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True)
        page.goto(Path('fusion_lab.html').resolve().as_uri())
        page.wait_for_function('record && record.plan')
        page.click('#study')
        for r in tested:
            i,j=map(int,r['key'].split('-'))
            raw=page.evaluate("([a,b])=>{index=a;j=b;show();return document.querySelector('#gallery canvas').toDataURL().split(',')[1]}",[i,j])
            assert hashlib.sha256(base64.b64decode(raw)).hexdigest()==r['sha'],r['key']
        page.set_viewport_size({'width':390,'height':850})
        assert page.evaluate('document.body.scrollWidth<=390')
        page.click('#next')
        assert page.locator('#gallery figure').count()==6
        page.click('#create')
        png,_,_=generate(page,ps[0]['text'],ps[0]['seeds'][0],'tone')
        assert hashlib.sha256(png).hexdigest()==tested[0]['sha']
        b.close()
    print('Verified all 96 live follow-up images, mobile layout and editor')

if __name__=='__main__':
    build()
    if '--test' in sys.argv:test()
