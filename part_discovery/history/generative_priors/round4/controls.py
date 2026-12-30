from round4.evaluate import ROOT,model,grids
import numpy as np,json
def main():
    a=model('ar');t=model('tree');m=model('mixture')
    out={}
    for split in ('validate','confirm'):
        x=grids(split)
        c={'ar_gaussian':a.scores(a.load(),x)[:,1],
           'tree_gaussian':t.bits(t.load(),x,simple=True),
           'single_global':m.bits(m.load('single'),x),
           'spectral_gaussian':m.gaussian_bits(m.load(),x)}
        z={k:np.array(json.loads((ROOT/(k+'_scores.json')).read_text())[split]['per_image']) for k in ['ar','tree','mixture']}
        out[split]={}
        for k,ref in [('ar_gaussian','ar'),('tree_gaussian','tree'),('single_global','mixture'),('spectral_gaussian','mixture'),('mixture','ar'),('tree','ar')]:
            v=(c|z)[k];d=v-z[ref]
            out[split][k]={'mean':v.mean(),'per_image':v.tolist(),'ref':ref,'delta':d.mean(),'half95':1.96*d.std(ddof=1)/np.sqrt(len(x)),'wins_for_ref':int((d>0).sum())}
            print(split,k,ref,round(v.mean(),5),round(d.mean(),5),round(out[split][k]['half95'],5),int((d>0).sum()),flush=True)
    (ROOT/'controls.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
