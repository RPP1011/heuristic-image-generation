"""Matched edits of the same portable scene, without ever reparsing a prompt."""
from plan import read,save,sha
from pathlib import Path
import json,io,zipfile,sys,base64,shutil
from copy import deepcopy
def render():
    from draw import embed,replay,encode
    from ground import Ground
    e=Ground()
    dest=Path('edits');dest.mkdir(exist_ok=True)
    rows=[]
    for i,prompt in enumerate(read('focus')):
        if prompt['task']!='support' or i%2==0:continue
        for seed,value in enumerate(prompt['seeds']):
            key=f'{i:02d}-{seed}'
            p=embed(e,e.plan(prompt['text'],value))
            host,guest=prompt['pair']
            h=next(i for i,l in enumerate(p['layers']) if l['kind']==host)
            j=next(i for i,l in enumerate(p['layers']) if l['kind']==guest)
            r=dict(key=key,seed=value,host=host,guest=guest,title=prompt['text'],credits=p['credits'],
                   index=h,masks=p['binding']['mended'],layout=p['binding']['action'],sources=p['layers'][h]['donors'],
                   hashes={},changed=bool(p['layers'][h].get('mend')))
            for repair in [0,1]:
                for show in [0,1]:
                    mode=f'{repair}{show}'
                    q=deepcopy(p)
                    if not repair:q['layers'][h].pop('mend',None)
                    q['layers'][j]['hidden83']=not show
                    buf=encode(replay(q))
                    (dest/(key+'-'+mode+'.png')).write_bytes(buf)
                    r['hashes'][mode]=sha(buf)
            assert r['hashes']['11']==read('focus_hashes')['ground'][key][0]
            rows.append(r)
    save('lab_rows',rows)
    print(len(rows),'pairs, host repair available',sum(v['changed'] for v in rows))

def build():
    from PIL import Image,ImageDraw,ImageFont
    from playwright.sync_api import sync_playwright
    rows=read('lab_rows')
    sheet=Image.new('RGB',(1084,1750),'#fbf8ee')
    ink=ImageDraw.Draw(sheet)
    def label(x,y,t,s=17):ink.text((x,y),t,fill='#163733',font=ImageFont.truetype('DejaVuSans-Bold.ttf',s))
    for i,t in enumerate(['Source texture','Repaired','Source + object','Repaired + object']):label(15+i*266,10,t,20)
    chosen=[j for j,q in enumerate(rows) if q['changed']][:6]
    for j,q in enumerate(rows):
        q['pics']={}
        for i,m in enumerate(['00','10','01','11']):
            b=Path('edits',q['key']+'-'+m+'.png').read_bytes()
            assert sha(b)==q['hashes'][m]
            with Image.open(io.BytesIO(b)) as im:
                if j in chosen:
                    y=46+chosen.index(j)*280
                    if i==0:label(15,y,q['key']+'    '+q['title'])
                    sheet.paste(im.resize((248,248),Image.Resampling.LANCZOS),(15+i*266,y+24))
                f=io.BytesIO()
                im.resize((408,408),Image.Resampling.LANCZOS).save(f,format='WEBP',quality=64)
                q['pics'][m]=base64.b64encode(f.getvalue()).decode()
    label(15,1729,'First six edited surfaces  ·  Source credits in the offline lab  ·  Photo adaptations CC BY-SA 2.0',13)
    sheet.save('edits.jpg',quality=89)
    s=Path('lab.html').read_text().replace('PAYLOAD',json.dumps(rows,separators=(',',':')).replace('<',r'\u003c'))
    path=Path('edit-viewer.html');path.write_text(s)
    with zipfile.ZipFile('edits.zip','w') as z:z.writestr(zipfile.ZipInfo('edits.html'),s.encode(),compress_type=zipfile.ZIP_DEFLATED)
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=b.new_page(offline=True,viewport={'width':390,'height':820})
        errors=[];page.on('pageerror',lambda err:errors.append(str(err)))
        page.goto(path.resolve().as_uri())
        assert page.locator('option').count()==16
        page.click('#next');page.click('#seed');page.click('#show');page.click('#fix')
        assert page.locator('#mode').inner_text()=='Source texture · Object hidden'
        page.select_option('#pick','15')
        page.wait_for_function('document.getElementById("pic").naturalWidth===408')
        assert page.evaluate('document.body.scrollWidth<=390') and not errors,errors
        b.close()
    print(Path('edits.zip').stat().st_size,'tested')
if __name__=='__main__':dict(render=render,build=build)[sys.argv[1]]()
