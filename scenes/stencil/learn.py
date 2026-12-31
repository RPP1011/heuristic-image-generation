"""Recover interaction outlines and fit a separate clothed figure texture bank."""
from plan import *
from mathops import *
from acquire import filename,fetch
from scipy.ndimage import distance_transform_edt
import sys
def crop(a):
    return dict(box=a['bbox'],pieces=a['segmentation'],image=a['image_id'])
def joints(a):
    return np.array(a['keypoints']).reshape(17,3)[[0,*range(5,17)]]
def body(a):
    item=crop(a)
    item['points']=joints(a)[:,:2].tolist()
    return item
def select(omit,bank):
    data={r['image']:r for r in bank}
    model=read('../tandem/model')
    people={r['person'] for r in model['stand']}
    props=set()
    for group in model['pairs'].values():
        for r in group['rows']:
            people.add(r['person']);props.add(r['object'])
    records={};pool=[]
    with zipfile.ZipFile('anno.zip') as z:
        dataA=json.load(z.open('annotations/person_keypoints_train2017.json'))
        for a in dataA['annotations']:
            if a['id'] in people:
                records[a['id']]=body(a)
                continue
            i=a['image_id']
            if i in omit or i not in data or a['iscrowd'] or a['num_keypoints']<15:continue
            x,y,w,h=a['bbox'];W,H=data[i]['size']
            if min(x,y,W-x-w,H-y-h)<3 or h<155 or w<52 or w>h:continue
            pts=joints(a)
            if pts[:,2].min()<1 or pts[0,2]<2 or pts[:,2].sum()<24:continue
            torso=np.linalg.norm(pts[1:3,:2].mean(0)-pts[7:9,:2].mean(0))
            if torso<.22*h or pts[0,1]>y+.28*h:continue
            text=' '.join(data[i]['texts']).lower()
            if not re.search(r'\b(shirt|jacket|coat|jeans|sweater|suit|uniform|sweatshirt|dress|pants|jersey|t-shirt|tshirt|outfit|vest|hoodie)\b',text):continue
            if re.search(r'\b(baby|child|toddler|kid|surfing|swimming|beach|pool|shirtless|topless|bikini|underwear|swimsuit|nude)\b',text):continue
            score=math.log(a['area'])+.1*pts[:,2].sum()-.4*abs(w/h-.46)
            pool.append((score,a['id'],a))
        del dataA
        dataA=json.load(z.open('annotations/instances_train2017.json'))
        for a in dataA['annotations']:
            if a['id'] in props:records[a['id']]=crop(a)
    assert set(records)==people|props
    with zipfile.ZipFile('outlines.zip','w') as z:
        z.writestr(zipfile.ZipInfo('outlines.json',date_time=(2020,1,1,0,0,0)),json.dumps(records,sort_keys=True,separators=(',',':')).encode(),compress_type=zipfile.ZIP_DEFLATED)
    print('outlines',len(people),len(props),len(pool),flush=True)
    seen={};meta={}
    for _,i,a in sorted(pool,reverse=True):
        if a['image_id'] not in seen:
            seen[a['image_id']]=i
            meta[i]=body(a)
    if '--discover' in sys.argv:
        good={}
        for j in range(0,len(seen),60):
            good.update(fetch([data[k] for k in list(seen)[j:j+60]]))
            if len(good)>=48:break
        chosen=[good[k] for k in seen if k in good][:48]
        save('wardrobe',chosen)
    else:
        chosen=read('wardrobe')
        fetch(chosen,True)
    assert len(chosen)>=8
    samples=[]
    with zipfile.ZipFile('fabric.zip','w') as z:
        def put(name,v):z.writestr(zipfile.ZipInfo(name,date_time=(2020,1,1,0,0,0)),v)
        for r in chosen:
            i=r['image'];path=filename(i)
            assert sha(path.read_bytes())==r['sha256']
            a=meta[seen[i]]
            rgb=cv.imread(str(path),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
            x,y,w,h=a['box'];factor=306/max(w,h)
            M=np.array([[factor,0,6-x*factor],[0,factor,6-y*factor]])
            pic=cv.warpAffine(rgb,M,(318,318))
            m=np.zeros((318,318),np.uint8)
            for part in a['pieces']:
                pts=(np.array(part).reshape(-1,2)-[x,y])*factor+6
                cv.fillPoly(m,[np.rint(pts).astype(np.int32)],1)
            iy,ix=distance_transform_edt(m==0,return_distances=False,return_indices=True)
            put(str(i)+'.webp',cv.imencode('.webp',pic[iy,ix],[cv.IMWRITE_WEBP_QUALITY,94])[1].tobytes())
            samples.append(dict(image=i,person=seen[i],points=((np.array(a['points'])-[x,y])*factor+6).round(4).tolist()))
        put('meta.json',json.dumps(samples,separators=(',',':')).encode())
    print(len(samples),'appearances',Path('fabric.zip').stat().st_size)
if __name__=='__main__':
    m=read('../tandem/model')
    omit={r['image'] for r in read('sources')+m['stand']}
    omit.update(r['image'] for g in m['pairs'].values() for r in g['rows'])
    select(omit,read('../motif/bank'))
    print('FITTED')
