"""Replay Perch and validate Tailor's joint controls in an offline browser."""
from render import *
import tempfile,zipfile
def main():
    with zipfile.ZipFile('tailor.zip') as z:assert z.read('tailor.html')==Path('tailor.html').read_bytes()
    with browser() as page,tempfile.TemporaryDirectory() as td:
        orig=Path(td,'perch.html')
        with zipfile.ZipFile('../perch/perch.zip') as z:orig.write_bytes(z.read('perch.html'))
        old=page.context.browser.new_page(offline=True)
        old.goto(orig.as_uri())
        def current():
            return sha(base64.b64decode(page.evaluate("image.toDataURL().split(',')[1]")))
        for p in read('focus.json')[::9]:
            text=p['text']
            seed=p['seeds'][0]
            b,_,_=draw(page,text,seed,'perch')
            original=old.evaluate("""([t,s])=>{
              $('text').value=t;$('seed').value=s;reset();paint();
              return image.toDataURL().split(',')[1]
            }""",[text,seed])
            assert sha(b)==sha(base64.b64decode(original))
        old.close()
        text='A man standing beside a bicycle.'
        b,r,_=draw(page,text,874,'tailor')
        assert page.locator('#fitting canvas').count()==1
        assert r['plan']['tailor']['people'][0]['after']<r['plan']['tailor']['people'][0]['before']
        def bend(value):
            page.evaluate("v=>{$('bendBody').value=v;paint()}",value)
            return current()
        assert len({bend(t) for t in [0,.3,.6,.86,1]})==5
        flat=bend(0)
        page.click('#reset')
        assert current()==sha(b)
        whole,r,_=draw(page,text,874,'whole')
        assert flat==sha(whole)
        assert page.locator('#bendBody').is_disabled()
        assert page.locator('#wardrobe').is_enabled()
        for sentence in ['A red apple.', 'A cat on a suitcase.', 'No people in a park.']:
            a,r,_=draw(page,sentence,874,'perch')
            z,s,_=draw(page,sentence,874,'tailor')
            assert a==z and not s['plan']['tailor']['people']
        draw(page,text,874,'tailor')
        page.set_viewport_size({'width':390,'height':820})
        assert page.evaluate('document.body.scrollWidth<=390')
        print('11 Perch replays, five bend levels, reset, zero-bend identity, three negative controls and mobile layout passed')
if __name__=='__main__':main()
