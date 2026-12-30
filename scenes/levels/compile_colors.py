"""Compile class palettes and a single neutral ramp from disjoint training summaries."""
from pathlib import Path
import json,numpy as np

def main():
    data=json.loads(Path('donors.json').read_text())
    source={r['image_id'] for r in json.loads(Path('sources.json').read_text()).values()}
    sm={r['image'] for examples in data.values() for r in examples}
    assert not sm & source and len(data)==79
    means={}
    for k,rows in data.items():
        arr=np.array([r['tones'] for r in rows])
        # A trimmed mean limits the influence of bright backgrounds in annotation holes.
        t=len(rows)//8
        means[k]=np.sort(arr,axis=0)[t:len(rows)-t].mean(0)
    gray=np.mean(list(means.values()),axis=0)@np.array([.299,.587,.114])
    # Store separate neutral and chromatic versions at matched class lightness.
    maps={}
    for k,c in means.items():
        L=c@np.array([.299,.587,.114])
        maps[k]=dict(colors=np.round(c).astype(int).tolist(),value=np.round(L).astype(int).tolist(),
                     count=len(data[k]))
    result=dict(classes=maps,global_gray=np.round(gray).astype(int).tolist(),
                images=len(sm),objects=sum(map(len,data.values())),overlap=len(source&sm))
    Path('colors.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print(len(sm),result['objects'],len(source&sm))
if __name__=='__main__':main()
