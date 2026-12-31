"""Replay the original renderer and exercise the actual UI offline."""
from render import *
import tempfile,zipfile
def main():
    with zipfile.ZipFile('tandem.zip') as z:assert z.read('tandem.html')==Path('tandem.html').read_bytes()
    with browser() as page,tempfile.TemporaryDirectory() as td:
        path=Path(td,'costume.html')
        with zipfile.ZipFile('../tailor/costume.zip') as z:path.write_bytes(z.read('costume.html'))
        old=page.context.browser.new_page(offline=True)
        old.goto(path.as_uri())
        old.wait_for_function('record')
        current=lambda:sha(base64.b64decode(page.evaluate("image.toDataURL().split(',')[1]")))
        for p in read('focus.json')[::12]+read('holdout.json')[::24]:
            text=p['text'];seed=p['seeds'][0]
            b,r,_=draw(page,text,seed,'tailor')
            original=old.evaluate("""([t,s])=>{
              $('text').value=t;$('seed').value=s;$('wardrobe').value='tailor';reset();paint();
              return image.toDataURL().split(',')[1]
            }""",[text,seed])
            assert sha(b)==sha(base64.b64decode(original))
        old.close()
        text='A man riding a bicycle on the street.'
        flat,_,_=draw(page,text,874,'apart')
        fitted,r,_=draw(page,text,874,'tandem')
        assert flat!=fitted and r['plan']['tandem']['active']
        def move(x):
            page.locator('#join').evaluate("(el,x)=>{el.value=x;el.dispatchEvent(new Event('change'))}",x)
            assert page.evaluate("!!record")
            return current()
        assert move(0)==sha(flat)
        assert len({move(x) for x in [0,.35,.65,1]})==4
        move(.3)
        page.click('#reset')
        assert current()==sha(fitted)
        for prompt in ['A man standing beside a horse.','A man with a bicycle and an umbrella.','A red apple.']:
            a,r,_=draw(page,prompt,874,'tandem')
            b,_,_=draw(page,prompt,874,'apart')
            assert sha(a)==sha(b)
        draw(page,text,874,'tandem')
        page.set_viewport_size({'width':390,'height':840})
        assert page.evaluate('document.body.scrollWidth<=390')
        print('12 original replays, interpolation, reset, three controls and mobile width passed')
if __name__=='__main__':main()
