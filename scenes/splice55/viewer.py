"""Build the self-contained, local object inspector. No network dependencies."""
from splice import *
from press import outline_program,get_db
import shutil
from playwright.sync_api import sync_playwright
def preview(data,mask=None):
    if mask is not None:
        ratio=np.clip(p['ratio'],.16,6)
        w=round(168*min(ratio,1));h=round(168*min(1/ratio,1))
        part=np.where(mask[:,:,None],data,230)
        out=np.full((176,176,3),230,'uint8')
        x=88-w//2;y=88-h//2
        out[y:y+h,x:x+w]=cv.resize(rgbbyte(part),(w,h),interpolation=cv.INTER_AREA)
    else:out=resize(data,160)
    return base64.b64encode(cv.imencode('.webp',out,[cv.IMWRITE_WEBP_QUALITY,65])[1]).decode()
def main():
    global p
    atlas=Atlas();templates=get_db()
    plans={k:select(atlas,outline_program(templates,r)) for k,r in read('../motif/confirm/programs').items()}
    rows=[]
    modes=['press','rigid','single','blend','straight','splice']
    names=['Press','Rigid','Single','Average','Straight','Splice']
    for item in read('nouns')['rows']:
        k,j=item['key'],item['layer']
        p=plans[k]['layers'][j]
        data,mask,aux=synth(atlas,p)
        weight=aux['weight'][:,:,None]
        palette=weight*np.array([44,148,242])+(1-weight)*np.array([147,158,21])
        sources=[preview(aux['a'],aux['ma']>0),preview(aux['b'],aux['mb']>0),preview(data,mask>.5),preview(palette,mask>.5)]
        test=[]
        for m,label in zip(modes,names):
            a=cv.imread(f'panels/{k}_{j}_{m}.png')
            test.append(dict(name=label,pic=preview(a),rank=item[m]['rank'],top=item[m]['top']))
        stats=item['measurements']['splice']
        assert p['fraction']==stats['fraction'] and p['images']==item['images']
        rows.append(dict(key=k,layer=j,label=p['kind'],prompt=plans[k]['text'],images=p['images'],
                         ids=sorted(set(p['images']+[p['source']])),sources=sources,test=test,share=p['fraction'],
                         iou=stats['iou'],corr=stats['corr']))
    payload=dict(rows=rows,refs={r['image']:r for r in read('sources')})
    doc=Path('inspect.html').read_text().replace('PAYLOAD',json.dumps(payload,separators=(',',':')).replace('<',r'\u003c'))
    path=Path('objects.html');path.write_text(doc)
    with zipfile.ZipFile('objects.zip','w',zipfile.ZIP_DEFLATED) as z:z.write(path)
    print('bytes',Path('objects.zip').stat().st_size)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':850})
        page.goto(path.resolve().as_uri())
        assert page.locator('#pick option').count()==270
        page.click('#prev');assert page.input_value('#pick')=='269'
        assert page.evaluate('document.body.scrollWidth<=390')
        for f in ['won','lost','miss','all']:
            page.select_option('#filter',f)
            assert page.locator('#pick option').count()>0
        page.focus('#opacity');page.keyboard.press('Home')
        assert page.locator('#mask').evaluate("n=>n.style.opacity==='0'")
        page.keyboard.press('End');page.keyboard.press('ArrowLeft')
        page.evaluate("document.querySelector('#opacity').value=42;document.querySelector('#opacity').dispatchEvent(new Event('input'))")
        page.set_viewport_size({'width':1200,'height':995})
        page.wait_for_function('document.images.length===10 && Array.from(document.images).every(i=>i.naturalWidth>0)')
        page.screenshot(path='objects.jpg',quality=87,full_page=True)
        b.close()
    print('VERIFIED')
if __name__=='__main__':main()
