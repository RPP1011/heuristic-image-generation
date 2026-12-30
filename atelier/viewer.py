"""Export both models as a stand-alone browser sampler."""
from generate import *
import json,base64

def export(path):
    with np.load(path) as weights:
        data=[]
        for c in range(10):
            m=extract(weights,c)
            data.append(dict(p=m['prob'].tolist(),r=m['basis'].shape[1],
                b=base64.b64encode(np.concatenate([m['mean'][:,None,:],m['basis']],1).astype('<f2').tobytes()).decode(),
                w=m.get('decoder',np.array([])).tolist()))
        return data

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path,nargs='?',default=Path('run'))
    args=parser.parse_args()
    models=[export(args.folder/name) for name in ['round_000.npz','fashion.npz']]
    page=(HERE/'template.html').read_text().replace('MODEL_DATA',json.dumps(models,separators=(',',':')))
    (args.folder/'fashion_lab.html').write_text(page)
