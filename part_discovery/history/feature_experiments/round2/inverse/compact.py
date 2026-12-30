"""Test a small appearance side channel at explicit fixed bit budgets."""
from continuous import *
def quantize(z,bits):
    levels=(2**np.array(bits,dtype=int)-1).astype('f')
    return (np.rint((z[...,62:62+len(bits)]+4)*levels/8)*8/levels-4)
choices={'mean10':[4,3,3],'mean24':[8,8,8],'color36':[4]*9,'color54':[6]*9}
def input_at(z,key):
    v=quantize(z,choices[key])
    return v.reshape(len(v),-1)
def run():
    g=load('groups');rng=np.random.default_rng(328)
    xx=[];yy=[]
    for i in g['discover']:
        z=features(i)
        pos=rng.choice(3136,384,replace=False)
        xx.append(select(z,pos));yy.append(tile(target(i))[pos])
    y=np.concatenate(yy).astype('f')
    x=np.concatenate(xx)
    st={k:fit(input_at(x,k),y) for k in choices}
    np.savez_compressed(root/'compact.npz',**{k+str(j):a for k,pair in st.items() for j,a in enumerate(pair)})
    out={k:[] for k in choices}
    for i in g['validate']:
        z=select(features(i),np.arange(3136))
        for k,(w,b) in st.items():
            a=input_at(z,k)
            out[k].append(np.clip(frame(a@w+b),0,255).round().astype('uint8'))
    scores={k:[metrics(img,target(i)) for img,i in zip(v,g['validate'])] for k,v in out.items()}
    for k,v in scores.items():log(k,np.mean(v,axis=0))
    np.savez_compressed(root/'previews_compact.npz',ids=g['validate'],**out)
    (root/'compact.json').write_text(json.dumps({'ids':g['validate'],'results':scores}))
if __name__=='__main__':run()
