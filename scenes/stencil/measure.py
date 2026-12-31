"""Check what moving layers changes. Never used by the renderer or the evaluator."""
from stencil import *

def measure(W,r):
    masks=[]
    for kind,layer in zip(['person','object'],r['layers']):
        a=W.shapes[str(layer[kind])]
        x,y,w,h=layer['rect']
        m=resize_mask(a,w,h,r['flip'])
        canvas=np.zeros((1024,1024),'uint8')
        canvas[y:y+h,x:x+w]=m
        masks.append(canvas)
    d=cv.distanceTransform(1-masks[1],cv.DIST_L2,5)
    m=masks[0].astype(bool)
    if not m.any() or not masks[1].any():return dict(gap=10.,overlap=0.,empty=True)
    return dict(gap=round(float(d[m].min()/r['layers'][0]['rect'][3]),6),overlap=round(float(masks[1][m].mean()),6),empty=False)
def resize_mask(a,w,h,flip):
    raw,s=silhouette(a)
    mask=raw[3:4+round(a['box'][3]*s),3:4+round(a['box'][2]*s)]
    return (cv.resize(mask[:,::-1] if flip else mask,(w,h))>.5).astype('uint8')
def main():
    W=Wardrobe()
    out={}
    for method in ['apart','stencil']:
        rows=read('focus_'+method)
        result={k:measure(W,v) for k,v in rows.items()}
        keys=[k for k in sorted(rows) if int(k[:2])%2==0]
        assert len(keys)==96
        close={str(t):sum(result[k]['gap']<=t for k in keys) for t in [.01,.03,.08]}
        beside=sum(result[k]['gap']>.03 and not result[k]['empty'] for k in result if k not in keys)
        out[method]=dict(action_close=close,beside_far=beside,empty=sum(r['empty'] for r in result.values()),rows=result)
        print(method,close,beside)
    save('contact',out)
    print('MEASURED')
if __name__=='__main__':main()
