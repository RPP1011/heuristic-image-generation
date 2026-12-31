"""Replay Perch and validate Cast's six editable choices in an offline browser."""
from render import *
import tempfile,zipfile
def main():
    with zipfile.ZipFile('cast.zip') as z:assert z.read('cast.html')==Path('cast.html').read_bytes()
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
        text='A dog sitting on a chair.'
        b,r,_=draw(page,text,874,'cast')
        assert len(r['plan']['cast']['layers'])==2
        page.evaluate("document.getElementById('candidates').parentNode.open=true")
        assert page.locator('#candidates button').count()==12
        images=set()
        for j in range(6):
            page.locator('#candidates button').nth(j).click()
            now=page.evaluate('record.plan')
            assert all(layer['selected']==j for layer in now['cast']['layers'])
            assert now['perch']==r['plan']['perch'] and now['background']==r['plan']['background']
            images.add(current())
        assert len(images)==6
        page.click('#reset')
        assert current()==sha(b)
        page.click('#swap')
        assert current()!=sha(b)
        page.click('#swap')
        assert current()==sha(b)
        page.set_viewport_size({'width':390,'height':820})
        assert page.evaluate('document.body.scrollWidth<=390')
        print('11 Perch replays, source overrides, reset, role changes and mobile layout passed')
if __name__=='__main__':main()
