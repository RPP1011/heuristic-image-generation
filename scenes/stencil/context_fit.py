"""Fit a small bank of disclosed backgrounds using train annotations only."""
from plan import *
from mathops import *
from acquire import filename

def fit():
    examples={r['image']:r for r in read('sources')}
    captions={r['image']:r['texts'] for r in read('../motif/bank') if r['image'] in examples}
    ann=defaultdict(list)
    with zipfile.ZipFile('anno.zip') as z:
        for a in json.load(z.open('annotations/instances_train2017.json'))['annotations']:
            if a['image_id'] in examples:ann[a['image_id']].append(a)
    rows=[]
    with zipfile.ZipFile('places.zip','w') as z:
        def put(name,v):z.writestr(zipfile.ZipInfo(name,date_time=(2020,1,1,0,0,0)),v)
        for i,meta in examples.items():
            assert sha(filename(i).read_bytes())==meta['sha256']
            rgb=cv.imread(str(filename(i)),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
            h,w=rgb.shape[:2]
            m=np.zeros((h,w),np.uint8)
            for a in ann[i]:
                if a['iscrowd']:
                    x,y,b,c=a['bbox']
                    cv.rectangle(m,(int(x),int(y)),(int(x+b+1),int(y+c+1)),255,-1)
                else:
                    for p in a['segmentation']:
                        cv.fillPoly(m,[np.rint(np.array(p).reshape(-1,2)).astype('i')],255)
            mask=cv.dilate((resize(m,160)>0).astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
            if mask.mean()>.57:continue
            pic=cv.inpaint(resize(rgb,160),mask,3,cv.INPAINT_TELEA)
            rows.append(dict(image=i,texts=captions[i],missing=round(float(mask.mean()),5)))
            put(str(i)+'.webp',cv.imencode('.webp',pic,[cv.IMWRITE_WEBP_QUALITY,85])[1].tobytes())
            put(str(i)+'.png',cv.imencode('.png',mask,[cv.IMWRITE_PNG_COMPRESSION,8])[1].tobytes())
        put('captions.json',json.dumps(rows,separators=(',',':')).encode())
    print(len(rows),Path('places.zip').stat().st_size,'FITTED')
if __name__=='__main__':fit()
