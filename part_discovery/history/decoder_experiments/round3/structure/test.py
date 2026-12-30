"""Replay output, strict ID geometry and uncertainty, and test invalid-ID poisoning."""
from round3.structure.run import *
from round3.shared import cache,encode,source

def main():
    assert not set(i for i,_,_ in cases('discover'))&set(i for i,_,_ in cases('validate')+cases('confirm'))
    for split,stem,prefix in [('validate','predictions',''),('confirm','confirm','confirm_')]:
        ref=cases(split)
        with np.load(OUT/(stem+'.npz')) as data:
            assert np.array_equal(data['cases'],ref)
            rgb=data['primary']
            for key in data:
                if key!='cases':assert data[key].dtype==np.uint8 and data[key].shape==(len(ref),36,36,3)
        with np.load(OUT/(prefix+'tokens.npz')) as tok:
            assert tok['truth'].shape==(len(ref),49)
            assert np.array_equal(tok['inside'],np.stack([hidden(y,x)[geometry(y,x)] for i,y,x in ref]))
        for j in [0,len(ref)//2,len(ref)-1]:
            i,y,x=ref[j]
            c=encode(source(i),y,x)
            a,b=ids(i)
            for key,v,g in [('a','valid',a),('b','valid_b',b)]:
                assert np.array_equal(c[key][c[v]],g[c[v]])
                c[key][~c[v]]=30000
            del c['z'],c['rgb']
            result=predict(c,y,x)
            assert np.array_equal(result,rgb[j])
            prob=post(cues(c,y,x),readout()['primary_mix'])
            np.testing.assert_allclose(prob.sum(1),1,atol=1.e-6)
        print(split,len(ref),'cases. Shapes and strict interior sites passed. Three poisoned-input replays passed.')
if __name__=='__main__':main()
