"""Build and test a self-contained word-to-region explorer."""
from learn import *
from playwright.sync_api import sync_playwright
import io,base64,shutil
def enc(b):return base64.b64encode(b).decode()
def build():
    with np.load('vocab.npz',allow_pickle=False) as z:
        words=z['words'].tolist()
        lookup=set(words)
        avg,std,c,lift=[z[k] for k in ('avg','std','centers','lift')]
    data=read('localized')
    credits=inventory()
    rows=[]
    with zipfile.ZipFile('pan.zip') as z:
        db=json.load(z.open('annotations/panoptic_train2017.json'))
        masks=zipfile.ZipFile(io.BytesIO(z.read('annotations/panoptic_train2017.zip')))
    labels={v['id']:v['name'] for v in db['categories']}
    ann={q['image_id']:q for q in db['annotations']}
    samples=[]
    for thing in (False,True):
        part=[q for q in data if len(q['words'])==1 and q['thing']==thing]
        samples.append([part[int((j+.5)*len(part)/12)] for j in range(12)])
    selected={q['id'] for k in samples for q in k}
    images={i:(b,w) for i,b,w in photos() if i in selected}
    for pair in zip(*samples):
        for q in pair:
            i=q['id'];assert withheld(i)
            b,w=images[i];row=ann[i]
            codes=closest(np.clip((features(b)-avg)/std,-5,5),c)
            m=cv.imdecode(np.frombuffer(masks.read('panoptic_train2017/'+row['file_name']),np.uint8),1).astype('i')
            ids=m[:,:,2]+m[:,:,1]*256+m[:,:,0]*65536
            region=np.isin(ids,[s['id'] for s in row['segments_info'] if labels[s['category_id']]==q['category']])
            matte=cv.resize(region.astype('uint8')*255,(N,N),interpolation=cv.INTER_AREA)
            rows.append(dict(**q,codes=codes.tolist(),photo=enc(b),mask=enc(cv.imencode('.png',matte)[1]),credit=credits[i],
                 related=[s for s,n in w.most_common() if s in lookup][:6]))
    payload=dict(rows=rows,words=words,lut=enc(np.rint(lift*90+100).astype('uint8').tobytes()))
    html=Path('explore.html').read_text().replace('PAYLOAD',json.dumps(payload,separators=(',',':')).replace('<',r'\u003c'))
    f=Path('explorer.html');f.write_text(html)
    with zipfile.ZipFile('explorer.zip','w') as z:z.writestr(zipfile.ZipInfo(f.name),html,compress_type=zipfile.ZIP_DEFLATED)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':820})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(f.resolve().as_uri())
        page.wait_for_function("document.querySelector('#metric').textContent.includes('AUC')")
        page.click('#prev');assert page.input_value('#pick')=='23'
        page.click('#next')
        page.wait_for_function("photo!==null")
        page.fill('#term','nonsenseXYZ');assert 'Select' in page.inner_text('#metric')
        page.fill('#term','grass');page.fill('#opacity','25')
        assert 'Select' not in page.inner_text('#metric')
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        b.close()
    print('EXPLORED',len(rows))
if __name__=='__main__':build()
