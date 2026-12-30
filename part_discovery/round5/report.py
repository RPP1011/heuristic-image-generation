"""Export the learned basis images and unfiltered sample grids for the interactive report."""
from round5.synthesize import *
import base64
def b64(a):return base64.b64encode(a.tobytes()).decode()
def png(a):return 'data:image/png;base64,'+b64(cv2.imencode('.png',a)[1])
def bundle(w,imgs,ref):
    side=imgs.shape[-1];freq=int(np.sqrt(w.shape[1]))
    axes=idctn(w.reshape(7,freq,freq),s=(side,side),axes=(1,2),norm='ortho')
    return dict(n=side,axes=b64(axes.astype('<f4')),images=list(map(png,imgs)),nearest=list(map(png,ref)))
def main():
    out={}
    ranking=json.loads((root/'ranking.json').read_text())
    for k in arms:
        p=np.load(root/k/'prior.npz')
        t=np.flatnonzero(p['keys']==ranking[k][0])[0]
        h=np.load(root/k/'draws.npz')['imgs'][t]
        w=np.load(root/k/'wide.npz')
        comp=np.load(root/k/'comparisons.npz')
        out[k]=[bundle(p['weights'][t],h,comp['nearest'])]
        for i in range(3):
            d=bundle(w['weights'][i],w['draws'][i],comp['wide_nearest'][i])
            d['count']=int((w['members'][i]>=0).sum())
            out[k].append(d)
    (root/'wheel_lab.html').write_text((root/'template.html').read_text().replace('__BANK__',json.dumps(out,separators=(',',':'))))
    (root/'work').mkdir(exist_ok=True)
    (root/'work'/'chart.json').write_text(json.dumps([a['images'][:5] for a in out['context']]))
if __name__=='__main__':main()
