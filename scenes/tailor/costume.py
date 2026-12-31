"""Exploratory caption-aware selector on Tailor. Only COCO training captions enter the new index."""
from collections import Counter,defaultdict
from pathlib import Path
import json,re,math,zipfile,sys
def learn():
    refs=json.loads(Path('../actors/actor_credits.json').read_text())
    ids={r['image_id']:k for k,r in refs.items()}
    assert len(ids)==len(refs)==94
    with zipfile.ZipFile('anno.zip') as z:
        rows=json.load(z.open('annotations/captions_train2017.json'))['annotations']
    counts=defaultdict(Counter)
    stop=set('the an a and in on with is at from for by to his her there that of has it this its their are as or who be through while into out some'.split())
    for a in rows:
        key=ids.get(a['image_id'])
        if key:
            counts[key].update(set(re.findall('[a-z]+',a['caption'].lower()))-stop)
    assert set(counts)==set(refs)
    df=Counter(w for c in counts.values() for w in c)
    table={k:{w:round(math.log((95)/(1+df[w]))*min(1,n/3)**.5,4) for w,n in sorted(c.items())} for k,c in sorted(counts.items())}
    Path('terms.json').write_text(json.dumps(table,separators=(',',':'))+'\n')
SCORE="""
    if(p.tailor.mode==='words'){
      const terms=bank.terms[row.id];
      const matches=[...new Set(bag.match(/[a-z]+/g)||[])].filter(w=>Object.hasOwn(terms,w));
      best.matches=matches.map(w=>[w,terms[w]]);
      best.bonus=.30*(1-Math.exp(-matches.reduce((z,w)=>z+terms[w],0)/3.8));
      best.value-=best.bonus;
    }
    candidates.push({...best,row});"""
def build():
    html=Path('tailor.html').read_text()
    for a,b in [
        ('Tailor studio ·','Costume studio ·'),('Tailor <i>studio','Costume <i>studio'),
        ('bank.wardrobe=[','bank.terms='+Path('terms.json').read_text().strip()+';\nbank.wardrobe=['),
        ('<select id="wardrobe">','<select id="wardrobe"><option value="words">Costume · pose and words</option>'),
        ("p.tailor.mode!=='tailor';","!['words','tailor'].includes(p.tailor.mode);"),
        ("$('wardrobe').value==='tailor'?","['tailor','words'].includes($('wardrobe').value)?"),
        ('    candidates.push({...best,row});',SCORE),
        ('pose:o.id,unit,','pose:o.id,unit,matches:chosen.matches,bonus:chosen.bonus,'),
        ("+' torso lengths RMS';","+' torso lengths RMS'+(rec.matches?' · words '+(rec.matches.map(([w])=>w).join(', ')||'none'):'');")]:
        assert html.count(a)==1,(a,html.count(a))
        html=html.replace(a,b)
    Path('costume.html').write_text(html)
    with zipfile.ZipFile('costume.zip','w') as z:
        z.writestr(zipfile.ZipInfo('costume.html',date_time=(2020,1,1,0,0,0)),html.encode(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
if __name__=='__main__':
    if '--fit' in sys.argv:learn()
    build()
