"""Compile silhouettes, appearance fields and editable assignments. No target RGB."""
from select_views import *
import base64
N=256
grid=np.indices((N,N),dtype='f')[::-1].transpose(1,2,0).copy()
def encode(img,ext='.png'):
    ok,data=cv2.imencode(ext,img,[cv2.IMWRITE_WEBP_QUALITY,86] if ext=='.webp' else [])
    assert ok
    return base64.b64encode(data).decode()
def image(r,flip):
    x,y,w,h=r['bbox']
    xy=((grid/255-.08)/.84*[w,h]+[x,y]).astype('f')
    src=cv2.imread(str(ROOT/r['im']['file_name']))
    rgb=cv2.remap(src,xy,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    m=raster(r,N)
    return (rgb[:,::-1].copy(),m[:,::-1].copy()) if flip else (rgb,m)

def outside(rgb,m):
    core=cv2.erode(m,np.ones((3,3),'uint8'))
    if core.sum()<max(100,m.sum()*.42):core=m
    _,ix=cv2.distanceTransformWithLabels(1-core,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    lut=np.zeros((ix.max()+1,3),np.uint8)
    lut[ix[core>0]]=rgb[core>0]
    return lut[ix]

def align(target,r,flip,names):
    rgb,m=image(r,flip)
    seg=maps(r,N,names,flip)
    flow=cv2.calcOpticalFlowFarneback(field(target),field(m),None,.5,4,35,5,7,1.5,0)
    uv=grid+flow
    tex=cv2.remap(outside(rgb,m),uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    seg=cv2.remap(seg,uv,None,cv2.INTER_NEAREST)
    tex[cv2.dilate(target,np.ones((9,9),'uint8'))==0]=128
    return tex,seg

def piece(tex,src,dst):
    def box(mask):
        x,y,w,h=cv2.boundingRect(mask)
        return np.array([x+w/2,y+h/2]),np.array([w,h])
    u,a=box(src);v,b=box(dst)
    uv=((grid-v)*np.clip(a/b,.44,2.2)+u).astype('f')
    moved=cv2.remap(src,uv,None,cv2.INTER_NEAREST)
    iou=(moved&dst).sum()/max(1,(moved|dst).sum())
    overlap=(src&dst).sum()/max(1,(src|dst).sum())
    # A poor correspondence keeps the global registration.
    if iou<.24 or iou<overlap+.03:return tex,float(overlap)
    tex2=cv2.remap(outside(tex,src),uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return tex2,float(iou)

def compile_map(z,m,names,fields,donors):
    z=z.copy();z[m==0]=0
    for k,c in zip(*np.unique(z,return_counts=True)):
        if c<40:z[z==k]=0
    outputs=[t.copy() for t,_ in fields]
    rows=[]
    for k in np.unique(z[m>0]):
        dst=((z==k)&(m>0)).astype('uint8')
        costs=[];support=[]
        for j,((t,s),d) in enumerate(zip(fields,donors)):
            src=(s==k).astype('uint8')
            quality=0.
            if k and src.sum()>=24:
                tex,quality=piece(t,src,dst)
                outputs[j][dst>0]=tex[dst>0]
            support.append(round(quality,4))
            costs.append(round(float(1.25*d['err']-quality),5))
        rows.append(dict(id=int(k),name=names[k-1] if k else 'other',area=int(dst.sum()),costs=costs,support=support))
    return dict(labels=encode(z),rows=rows,strip=encode(np.hstack(outputs),'.webp'))

def main():
    groups=eligible(load());db={};learned=json.loads(Path('learned.json').read_text())
    scenes=json.loads(Path('selection.json').read_text())
    for name,rows in sorted(groups.items()):
        M,D=descriptor(rows)
        group=[]
        for s in [s for s in scenes if s['name']==name]:
            j=s['index'];r=rows[j];m=raster(r,N)
            data=learned[str(r['id'])];labels=data['labels']
            donors=s['donors']
            refs=[rows[d['index']] for d in donors]
            ids=['paco'+str(t['id']) for t in refs]
            fields=[align(m,t,d['flip'],labels) for t,d in zip(refs,donors)]
            pred=cv2.resize(np.array(data['mask'],np.uint8),(N,N),interpolation=cv2.INTER_NEAREST)
            truth=maps(r,N,labels)
            alpha=cv2.merge([np.zeros_like(m)]*3+[cv2.GaussianBlur(255*m,(3,3),.65)])
            group.append(dict(id='layout'+str(r['id']),image=r['image_id'],ratio=round(float(np.exp(D[j])),5),
                  alpha=encode(alpha),ids=ids,part_neighbors=data['neighbors'],**basis(rows,j,M,D),
                  whole=encode(np.hstack([t for t,_ in fields]),'.webp'),
                  predicted=compile_map(pred,m,labels,fields,donors),annotated=compile_map(truth,m,labels,fields,donors)))
        db[name]=group
        print(name,[len(x['predicted']['rows']) for x in group],flush=True)
    dump('atlas_parts',db)
    print('done')
if __name__=='__main__':main()
