"""Store the control scales from the evaluation protocol and a renderer parity fixture."""
from benchmark import *
def calibrate(folder):
    out=[]
    fixture={}
    for c in range(6):
        m=read(folder/f'class{c}.npz')
        scales=[]
        for k in range(len(m['weight'])):
            rng=t.Generator(device=D).manual_seed(310000+100*c+k)
            j=t.multinomial(m['material_prob'][k],256,replacement=True,generator=rng)
            z=m['mean'][k]+t.randn(256,72,device=D,generator=rng)@m['root'][k].T
            z[:,45:48]+=m['effect'][j]
            noise=t.randn(256,64,64,device=D,generator=rng)
            im=render(m,z,noise)
            v=features(im)
            scales.append(v.std(0).clamp_min(1e-6).tolist())
            if k==0:
                for name,a in [('z',z),('noise',noise),('y',v),('pixels',im.permute(0,2,3,1))]:
                    fixture[str(c)+name]=a[0].cpu().numpy()
        out.append(scales)
    (folder/'scales.json').write_text(json.dumps(out,separators=(',',':')))
    np.savez_compressed(folder/'parity.npz',**fixture)
if __name__=='__main__':calibrate(Path('model'))
