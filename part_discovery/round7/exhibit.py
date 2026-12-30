"""Use the real renderer outputs for the static figure and offline comparison."""
from round7.editor import *
from base64 import b64encode
import json,sys
def uri(x):return 'data:image/png;base64,'+b64encode(cv2.imencode('.png',x)[1]).decode()
def main():
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
    (D/'work').mkdir(exist_ok=True)
    src=np.load(D/'draws.npz');six=np.load(D/'six.npz');r=np.load(D/'registrations.npz');s=load()
    state={'original':[uri(a) for a in src['original']],'z':src['z'].tolist()}
    chart=[]
    keys=['original','spacing','size','feedback','combined']
    for key in keys:
        chart.append([uri(a) for a in src[key][:3]])
        if key=='original':continue
        arr={}
        for mode in ('full','raw','six','warp'):
            if mode=='warp':
                if key not in ('size','spacing'):continue
                kw=cases[key]
                _,uv=frame(s,kw.get('separation',1),kw.get('scale',1))
                pic=[remap(a,uv) for a in src['original']]
                from round7.measure import register
                t=np.array([[register(a,b,c) for c in anchors] for a,b in zip(src['original'],pic)])
            else:
                pic=six[key] if mode=='six' else src[key+('_raw' if mode=='raw' else '')]
                t=r[key+'_'+mode]
            arr[mode]=[]
            for j,a in enumerate(pic):
                diff=abs(a.astype('f')-src['original'][j])
                arr[mode].append(dict(pic=uri(a),delta=uri((diff*4).clip(0,255).astype('uint8')),
                    sep=float(np.linalg.norm(t[j,1,:2]-t[j,0,:2])/L),scale=float(t[j,:,2].mean()),
                    sim=float(t[j,:,3].min()),global_z=(six[key+'_z'][j].tolist() if mode=='six' else None)))
        state[key]=arr
    (D/'work/chart.json').write_text(json.dumps(chart))
    page=(D/'viewer.template').read_text().replace('INSERT_DATA',json.dumps(state,separators=(',',':')))
    (folder/'part_controls.html').write_text(page)
if __name__=='__main__':main()
