from reconstruct import *
from prequant import prequant
from encode_cpu import words,D
def features(i):
    a=cv2.imread('photos/'+str(i)+'.jpg',cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    src=cv2.resize(a,(192,192),interpolation=cv2.INTER_AREA)[:,:,::-1].astype('f')
    return prequant(src,168)
def select(z,idx):
    # Two nearest patch centers on each axis. Repeat at borders.
    y,x=idx//56,idx%56
    u=(y[:,None]-2+np.arange(2)).clip(0,52)
    v=(x[:,None]-2+np.arange(2)).clip(0,52)
    return z[u[:,:,None],v[:,None,:]].reshape(-1,4,71)
def model_input(z,k):
    return z[:,:,{'color':slice(62,None),'edges':slice(0,62),'full':slice(None)}[k]].reshape(len(z),-1)
def fit(a,y):
    x0=a.mean(0,dtype='d').astype('f');m=y.mean(0,dtype='d').astype('f')
    a=a-x0;y=y-m
    gram=a.T@a
    gram.flat[::len(gram)+1]+=.001*gram.trace()/len(gram)
    w=np.linalg.solve(gram.astype('d'),(a.T@y).astype('d')).astype('f')
    return w,m-x0@w
def decode(z,k,w):
    a=model_input(select(z,np.arange(3136)),k)
    return np.clip(frame(a@w[0]+w[1]),0,255).round().astype('uint8')
if __name__=='__main__':
    ids=load('groups')
    rng=np.random.default_rng(328)
    xx=[];yy=[]
    for j,i in enumerate(ids['discover']):
        z=features(i)
        if j<4:
            a=z.reshape(-1,71)
            score=np.hstack([a,a*a]).astype('e').astype('f')@D['coef']+D['bias']
            assert np.array_equal(score.argmax(1),np.load(f'cache/{i}.npz')['a168'].ravel())
        pos=rng.choice(3136,384,replace=False)
        xx.append(select(z,pos));yy.append(tile(target(i))[pos])
    x=np.concatenate(xx);y=np.concatenate(yy).astype('f')
    del xx,yy
    keys=['edges','color','full']
    st={k:fit(model_input(x,k),y) for k in keys}
    np.savez_compressed(root/'continuous.npz',**{k+str(j):a for k,pair in st.items() for j,a in enumerate(pair)})
    log('trained',x.shape)
    out={k:[] for k in keys}
    for i in ids['validate']:
        z=features(i)
        for k in keys:out[k].append(decode(z,k,st[k]))
    scores={k:[metrics(img,target(i)) for img,i in zip(v,ids['validate'])] for k,v in out.items()}
    for k,v in scores.items():log(k,np.mean(v,axis=0))
    np.savez_compressed(root/'previews_continuous.npz',ids=ids['validate'],**out)
    (root/'continuous.json').write_text(json.dumps({'ids':ids['validate'],'results':scores}))
