"""Exercise the real controls offline. Compare against full-resolution saved hashes."""
import base64,zipfile
from render import MORE,draw,sha,read,browser,ROOT,Path,STYLES,VIEWS

def main():
    with zipfile.ZipFile('clarity.zip') as z:assert z.read('clarity.html')==Path('clarity.html').read_bytes()
    hashes,layers={**read('hashes.json'),**read('more_hashes.json')},read('layers.json')
    prompts=read(ROOT/'prompts.json')
    with browser() as page:
        def current():
            return sha(base64.b64decode(page.evaluate("image.toDataURL().split(',')[1]")))
        assert page.input_value('#style')=='chroma' and float(page.input_value('#warp'))==0
        fresh=read('fresh_hashes.json')
        for p in read('holdout.json')[::8]:
            page.fill('#text',p['text'])
            page.fill('#seed',str(p['seeds'][0]))
            page.click('#form button')
            assert current()==fresh['chroma'][f"{p['index']:02d}-0"][0]
        for m in [*STYLES,*MORE]:
            for i in [4,40,48,63,72,81,95]:
                p=prompts[i]
                png,r,_=draw(page,p['text'],p['seeds'][0],m)
                assert sha(png)==hashes[m][f'{i:02d}-0'][0]
                assert r['credit']
                for o in r['plan']['objects']:
                    if m in ('palette','clarity') and 'ordinal' in o:
                        q=o['ordinal']
                        assert q['source'] not in q['colors'] and len(set(q['colors']))==2
        for m in ['anchor','clarity']:
            for k in ['48-0-17','48-0-73','50-0-1','63-0-6']:
                p=prompts[int(k[:2])]
                draw(page,p['text'],p['seeds'][0],m)
                row=layers[m][k]
                page.select_option('#part',row['name'])
                for v in VIEWS:
                    page.select_option('#isolation',v)
                    assert current()==row[v],(m,k,v)
                page.select_option('#isolation','scene')
                assert current()==hashes[m][k[:4]][0]
        p=prompts[48]
        png,r,_=draw(page,p['text'],p['seeds'][0],'chroma')
        page.select_option('#shape','0')
        a=current()
        page.select_option('#shape','1')
        assert current()!=a
        page.click('#reset')
        assert current()==sha(png)
        page.set_viewport_size({'width':390,'height':850})
        assert page.evaluate('document.body.scrollWidth<=390')
        print('12 default holdout checks, 63 full renders, 48 isolated views, 8 restorations, attribution, structure edit and mobile width passed')
if __name__=='__main__':main()
