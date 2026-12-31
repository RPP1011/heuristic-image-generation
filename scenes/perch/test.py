"""Exercise the real UI offline and verify deterministic role edits."""
import zipfile
from render import *
def main():
    with zipfile.ZipFile('perch.zip') as z:assert z.read('perch.html')==Path('perch.html').read_bytes()
    with browser() as page:
        def current():
            return sha(base64.b64decode(page.evaluate("image.toDataURL().split(',')[1]")))
        def plan():return page.evaluate('record.plan')
        assert page.input_value('#constraint')=='perch'
        hashes=read('paired_hashes.json')
        for p in read('pairs.json')[::4]:
            k=f"{p['index']:02d}-0"
            page.fill('#text',p['text'])
            page.fill('#seed',str(p['seeds'][0]))
            page.click('#form button')
            before=plan()
            h=current()
            assert h==hashes['perch'][k][0] and before['perch']['active']
            page.click('#swap')
            after=plan()
            assert current()!=h and before['objects']==after['objects']
            assert before['background']==after['background']
            assert before['perch']['a']==after['perch']['b']
            page.click('#swap')
            assert current()==h
            page.check('#guides')
            assert current()!=h
            page.click('#reset')
            assert current()==h
            for mode in ['off','box','perch']:
                page.select_option('#constraint',mode)
                assert current()==hashes[mode][k][0]
        for text,kind,sub in [('A cat under a chair','above','chair'),('a dog to the right of a cat','left','cat')]:
            _,r,_=draw(page,text,123,'perch')
            rel=r['plan']['perch']
            assert rel['active'] and rel['kind']==kind and rel['upperOrLeft']==sub,rel
        page.set_viewport_size({'width':390,'height':830})
        assert page.evaluate('document.body.scrollWidth<=390')
        print('12 role swaps with frozen appearance and backdrop, guides, reset, 36 mode replays, inverse directions and mobile width passed')
if __name__=='__main__':main()
