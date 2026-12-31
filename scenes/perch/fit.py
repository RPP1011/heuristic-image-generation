"""Learn support size and overlap from captioned COCO training pairs."""
from pathlib import Path
from collections import defaultdict
import re,json,zipfile,statistics,math

def learn():
    with zipfile.ZipFile('anno.zip') as z:
        inst=json.load(z.open('annotations/instances_train2017.json'))
        names={r['id']:r['name'] for r in inst['categories']}
        boxes=defaultdict(dict)
        for r in inst['annotations']:
            if r['iscrowd'] or r['area']<256:continue
            k=names[r['category_id']]
            by=boxes[r['image_id']]
            by[k]=None if k in by else r['bbox']
        del inst
        captions=json.load(z.open('annotations/captions_train2017.json'))['annotations']
    words={x:x for x in names.values()}
    words.update({'sofa':'couch','table':'dining table','phone':'cell phone','bike':'bicycle','plane':'airplane'})
    rx=re.compile(r'\b('+'|'.join(sorted(words,key=len,reverse=True))+r')\b')
    seen=set()
    groups=defaultdict(list)
    for c in captions:
        i=c['image_id']
        matches=list(rx.finditer(c['caption'].lower()))
        for l,r in zip(matches,matches[1:]):
            if not re.search(r'\b(on|atop)\b',l.string[l.end():r.start()]):continue
            a,b=words[l[0]],words[r[0]]
            if a==b or (i,a,b) in seen:continue
            u,v=boxes[i].get(a),boxes[i].get(b)
            if not u or not v:continue
            x,y,w,h=u
            X,Y,W,H=v
            dx=(x+w/2-X-W/2)/W
            depth=(y+h-Y)/min(h,H)
            if abs(dx)>.5 or not -.08<=depth<=.8 or y+h/2>=Y+H/2:continue
            seen.add((i,a,b))
            row=[math.log(max(w,h)/max(W,H)),depth,abs(dx)]
            for k in ['*','upper:'+a,'lower:'+b,a+'|'+b]:
                groups[k].append(row)
    table={k:[len(rows),*[round(statistics.median(v),6) for v in zip(*rows)]]
           for k,rows in sorted(groups.items()) if len(rows)>=3}
    assert table['*'][0]>200
    Path('model.json').write_text(json.dumps(table,indent=1)+'\n')
    print(len(table),'groups',table['*'])
if __name__=='__main__':learn()
