"""Package first applicable cases by program structure, independent of evaluation scores."""
from draw_scene import *
def main():
    db=model();atlas=Atlas()
    prompts=read('holdout')
    baseline=read('splice_plans');stage=read('stage_plans')
    H=read('fresh_hashes')
    examples=[];seen=set()
    with zipfile.ZipFile('examples.zip','w',zipfile.ZIP_DEFLATED) as z:
        for label,condition in [('one',lambda k:len(baseline[k]['layers'])==1 and baseline[k]['layers'][0]['word']),('many',lambda k:len(baseline[k]['layers'])>=3),
                                ('word',lambda k:bool(stage[k]['translations'])),('pair',lambda k:'placement' in stage[k])]:
            key=next((k for k in sorted(stage) if condition(k) and k[:2] not in seen),None)
            if key is None:continue
            seen.add(key[:2])
            i,j=map(int,key.split('-'))
            r=prompts[i]
            for method in (['splice','stage'] if label=='word' else ['stage'] if label=='pair' else ['splice']):
                scene=prepare(db,atlas,r['text'],r['seeds'][j],method=='stage',method=='stage')
                scene['engine']=method
                dest=Path('examples',label+'-'+method+'.png')
                output(atlas,scene,dest)
                assert scene['sha256']==H[method][key][0]
                assert dest.read_bytes()==Path('fresh',method,key+'.png').read_bytes()
                for f in (dest,dest.with_suffix('.json')):z.write(f,f.name)
                examples.append(dict(key=key,file=dest.name))
        z.writestr('index.json',json.dumps(examples,indent=2)+'\n')
    print(examples,Path('examples.zip').stat().st_size,'VERIFIED')
if __name__=='__main__':main()
