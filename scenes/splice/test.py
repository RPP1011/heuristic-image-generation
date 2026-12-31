"""Compare every fitted assembly with independent Python indexing. Test UI and output."""
import base64,gzip,json,zipfile
from pathlib import Path
from render import draw,browser,read,sha
from fit import decode,ranks,join,studio
from audit import unpack

def check_bank(page):
    specs=json.loads(gzip.decompress(Path('cuts.json.gz').read_bytes()))
    count=0
    for name,views in ranks().items():
        checks=page.evaluate("""name=>{
          const out=[];
          for(const [v,fields] of bank.ranks[name].entries()){
            for(const cuts of bank.cuts[name][v])for(const key of ['straight','splice','triple']){
              const [r,t]=assemble(fields,cuts[key]);
              out.push([btoa(r),btoa(String.fromCharCode(...t))]);
            }
          }
          return out;
        }""",name)
        for v,view in enumerate(views):
            fields=decode(view)
            for spec in specs[name][v]:
                for mode in ['straight','splice','triple']:
                    s=spec[mode]
                    f,ids=join(fields,s['order'],s['axis'],unpack(s))
                    a,b=checks.pop(0)
                    assert base64.b64decode(a)==f.tobytes()
                    assert base64.b64decode(b)==ids.astype('uint8').tobytes()
                    count+=1
        assert not checks
    assert count==1008
    print('verified ranks and owner labels',count,flush=True)

def main():
    with zipfile.ZipFile('splice.zip') as z:assert z.read('splice.html')==Path('splice.html').read_bytes()
    hashes=read('fresh_hashes.json')
    prompts=read('holdout.json')
    with browser() as page:
        check_bank(page)
        def current():
            return sha(base64.b64decode(page.evaluate("image.toDataURL().split(',')[1]")))
        for i in [0,6,12,17,35,42,48,50,63,69,76,86,94]:
            p=prompts[i]
            key=f'{i:02d}-0'
            page.fill('#text',p['text'])
            page.fill('#seed',str(p['seeds'][0]))
            page.click('#form button')
            assert current()==hashes['splice'][key][0]
            if not hashes['splice'][key][1]:continue
            page.select_option('#donorMap','1')
            assert current()!=hashes['splice'][key][0]
            page.select_option('#donorMap','0')
            for m in ['chroma','straight','triple','splice']:
                page.select_option('#join',m)
                assert current()==hashes[m][key][0],(m,i)
            assert page.evaluate('!!record.credit && record.plan.objects.some(o=>o.ordinal?.join.images.length===2)')
        page.select_option('#join','triple')
        page.click('#reset')
        assert current()==hashes['splice'][key][0]
        page.set_viewport_size({'width':390,'height':850})
        assert page.evaluate('document.body.scrollWidth<=390')
        # Check an independent copy of the original UI in a separate page.
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f=Path(d,'clarity.html')
            f.write_text(studio())
            old=page.context.browser.new_page(offline=True)
            old.goto(f.as_uri())
            for i in [0,6,12,17,35,42,48,50,63,69,76,86,94]:
                p=prompts[i]
                raw=old.evaluate("""([t,s])=>{
                  $('text').value=t;$('seed').value=s;reset();paint();
                  return image.toDataURL().split(',')[1];
                }""",[p['text'],p['seeds'][0]])
                assert sha(base64.b64decode(raw))==hashes['chroma'][f'{i:02d}-0'][0]
            old.close()
    print('13 default outputs and prior Clarity replays, map, modes, mobile width and reset passed')
if __name__=='__main__':main()
