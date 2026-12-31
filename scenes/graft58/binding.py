"""Independent semantic probes on both halves, plus model-free edit measurements."""
from report import read
import hashlib,json,torch,numpy as np,open_clip
from PIL import Image
from pathlib import Path
def main():
    prompts=read('focus')
    labels=sorted({p['term'] for p in prompts}|{p['anchor'] for p in prompts})
    assert len(labels)==54
    net,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    net.eval()
    tokenizer=open_clip.get_tokenizer('ViT-B-32-quickgelu')
    out={};H=read('focus_hashes')
    pairs=[]
    def flush():
        if not pairs:return
        embeds=net.encode_image(torch.stack([t[1] for t in pairs]).cuda(),normalize=True).cpu().numpy()
        for (k,_,u),v in zip(pairs,embeds):
            sim=v@names.T
            i=int(k[-4:-2]);p=prompts[i]
            fg=labels.index(p['term']);other=labels.index(p['anchor'])
            out[k][u]=dict(first=labels[int(sim.argmax())],rank=1+int((sim>sim[fg]).sum()),
                     anchor=1+int((sim>sim[other]).sum()),delta=float(sim[fg]-sim[other]))
        pairs.clear()
    with torch.inference_mode():
        names=net.encode_text(tokenizer(['a photo of a '+v for v in labels]).cuda(),normalize=True).cpu().numpy()
        for m,h in H.items():
            for key in sorted(h):
                k=m+'/'+key;i=int(key[:2]);p=prompts[i]
                f=Path('focus',k+'.png')
                assert hashlib.sha256(f.read_bytes()).hexdigest()==h[key][0]
                with Image.open(f) as im:rgb=im.convert('RGB')
                x=np.asarray(rgb)
                value=out[k]={}
                for u,a in [('left',0),('right',512)]:
                    pairs.append((k,prep(rgb.crop((a,256,a+512,768))),u))
                if i%2==0:
                    red=x.astype('i2')
                    for shift,task in [(1,'color'),(2,'noun')]:
                        # Noun comparison on red rows from the first member of each pair.
                        if shift==2 and i%4:continue
                        with Image.open(Path('focus',m,f'{i^shift:02d}-'+key[-1]+'.png')) as im:
                            dx=red-np.array(im.convert('RGB'),dtype='i2')
                        d=np.abs(dx).max(axis=2)>12
                        value[task]=dict(left=float(d[:,:512].mean()),right=float(d[:,512:].mean()),
                            red_blue=float((dx[:,:512,0]-dx[:,:512,2]).mean()))
                if len(pairs)==32:flush()
            flush()
            print(m,len(out),flush=True)
    Path('binding.json').write_text(json.dumps(out,separators=(',',':'),sort_keys=True)+'\n')
    print('BOUND')
if __name__=='__main__':main()
