"""Summarize common geometry, foreground tone and surrounding light per training scene."""
import numpy as np,cv2 as cv
import io,json,zipfile,hashlib
from pathlib import Path
from plan import save,read

def run():
    rows=read('plates')
    credits={v['image']:v for v in read('sources')+read('extra_sources')}
    with zipfile.ZipFile('pan.zip') as z:
        db=json.load(z.open('annotations/panoptic_train2017.json'))
        masks=zipfile.ZipFile(io.BytesIO(z.read('annotations/panoptic_train2017.zip')))
    names={v['id']:v['name'] for v in db['categories'] if v['isthing']}
    ann={v['image_id']:v for v in db['annotations']}
    result={};n=0
    for q in rows:
        i=q['id']
        b=Path('photos',str(i)+'.jpg').read_bytes()
        assert hashlib.sha256(b).hexdigest()==credits[i]['sha256']
        rgb=cv.imdecode(np.frombuffer(b,np.uint8),1)
        a=ann[i]
        im=cv.imdecode(np.frombuffer(masks.read('panoptic_train2017/'+a['file_name']),np.uint8),1).astype('i')
        ids=im[:,:,2]+256*im[:,:,1]+65536*im[:,:,0]
        h,w=ids.shape
        actors=[r for r in a['segments_info'] if r['category_id'] in names]
        stuff=(ids!=0)&~np.isin(ids,[s['id'] for s in actors])
        entries=[]
        for r in sorted(actors,key=lambda r:-r['area']):
            if r.get('iscrowd') or r['area']<=.005*h*w:continue
            x,y,dx,dy=r['bbox']
            fg=ids==r['id']
            # The ring is restricted to labeled scenery. Exclude neighboring instances.
            k=max(4,int(np.sqrt(dx*dy)*.19))
            ring=cv.dilate(fg.astype('uint8'),np.ones((k*2+1,k*2+1),'uint8'))>0
            ring&=stuff
            if ring.sum()<100:ring=stuff
            def avg(m):return np.rint(rgb[m].mean(0)).astype(int).tolist()
            left=fg.copy();left[:,x+dx//2:]=0
            right=fg&~left
            slope=round(float(rgb[right].mean()-rgb[left].mean()),1) if right.any() and left.any() else 0.
            entries.append(dict(kind=names[r['category_id']],box=np.round([(x+dx*.5)/w,(y+dy*.5)/h,dx/w,dy/h],5).tolist(),
                area=round(r['area']/(h*w),5),color=avg(fg),surround=avg(ring),slope=slope,
                spread=round(float(rgb[fg].mean(1).std()),2)))
            n+=1
            if len(entries)>=6:break
        result[str(i)]=entries
    save('joints',result)
    print(len(result),n,'JOINT')
if __name__=='__main__':run()
