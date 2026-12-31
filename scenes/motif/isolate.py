"""Post hoc recognition diagnostic on the same layers as the untouched confirmation renders."""
from press import *
from plan import save,read
from acquire import filename
from catalog import polygon
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
def photo(p):
    a=LOOKUP[p['annotation']]
    x,y,w,h=a['bbox']
    N=256
    raw=cv.imread(str(filename(p['source'])),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
    scale=N/max(w,h)
    M=np.array([[scale,0,160-scale*(x+w/2)],[0,scale,160-scale*(y+h/2)]])
    mask=np.zeros(raw.shape[:2],'uint8')
    for part in a['segmentation']:cv.fillPoly(mask,[np.rint(np.asarray(part).reshape(-1,2)).astype(np.int32)],255)
    arr=cv.warpAffine(raw,M,(320,320))
    alpha=cv.warpAffine(mask,M,(320,320)).astype('f')/255
    return arr,alpha
def normalize(data,mask):
    y,x=np.where(mask>.5)
    r=np.s_[y.min():y.max()+1,x.min():x.max()+1]
    v=data[r].astype('f')*mask[r][:,:,None]+230*(1-mask[r][:,:,None])
    h,w=v.shape[:2]
    size=round(w*260/max(h,w)),round(h*260/max(h,w))
    a=np.full((320,320,3),230,'uint8')
    x=(320-size[0])//2;y=(320-size[1])//2
    a[y:y+size[1],x:x+size[0]]=rgbbyte(cv.resize(v,size,interpolation=cv.INTER_AREA if max(h,w)>260 else cv.INTER_CUBIC))
    return a
def task(args):
    k,j,p=args
    assert p['annotation']==plates[k][j]['annotation']
    entry=dict(key=k,layer=j,label=p['kind'],source=p['source'],annotation=p['annotation'])
    p['extent']=.42
    for mode in ['motif','ink','press','rigid','photo']:
        ink=(61,53,38)
        if mode=='photo':x=photo(p)
        elif mode=='motif':x=draw_object(db,p,ink,'motif')
        else:x=draw_plate(db,archive,p,ink,mode)
        a=normalize(*x)
        path=Path('panels',f'{k}_{j}_{mode}.png')
        path.write_bytes(encode(a))
    return entry
if __name__=='__main__':
    db=model();archive=get_db()
    groups=read('groups')
    LOOKUP={a['id']:a for entries in groups.values() for g in entries for a in g['rows']}
    plates=read('confirm/plates')
    Path('panels').mkdir(exist_ok=True)
    todo=[(k,j,p) for k,r in read('confirm/programs').items() for j,p in enumerate(outline_program(archive,r)['layers'])]
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(task,todo))
    save('panel_index',dict(rows=rows,labels=sorted(db['classes'])))
    print('PANELS',len(rows))
