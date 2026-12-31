"""External CLIP scene-word test. Score the named class against all other scene labels."""
from pathlib import Path
from PIL import Image
import open_clip,torch,hashlib,json,numpy as np,re
def read(f):return json.loads(Path(f+'.json').read_text())
@torch.inference_mode()
def score():
    ps=read('natural')
    m,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    m.eval()
    tokenize=open_clip.get_tokenizer('ViT-B-32-quickgelu')
    def encode(strings):return m.encode_text(tokenize(strings).cuda(),normalize=True).cpu().numpy()
    vocab=sorted(set(p['word'] for p in ps))
    # Two tests: other words in identical context and free-standing labels.
    context=[]
    for p in ps:
        context.append(encode([re.sub(r'\b'+p['word']+r'((?:es|s)?)\b',lambda r:w+r[1],p['text'],flags=re.I) for w in vocab]))
    lexical=encode(['an image showing '+w for w in vocab])
    results={}
    for method,rows in read('natural_hashes').items():
        keys=sorted(rows);out={}
        for start in range(0,len(keys),32):
            batch=keys[start:start+32]
            images=[]
            for k in batch:
                f=Path('natural',method,k+'.png')
                assert hashlib.sha256(f.read_bytes()).hexdigest()==rows[k][0]
                with Image.open(f) as im:images.append(prep(im.convert('RGB')))
            for k,v in zip(batch,m.encode_image(torch.stack(images).cuda(),normalize=True).cpu().numpy()):
                i=int(k[:2]);j=vocab.index(ps[i]['word'])
                out[k]={}
                for name,mat in [('context',context[i]),('label',lexical)]:
                    sim=mat@v;other=np.delete(sim,j)
                    out[k][name]=[int(1+sum(other>=sim[j])),round(float(sim[j]-max(other)),6),vocab[int(sim.argmax())]]
        results[method]=out
    Path('ground.json').write_text(json.dumps(dict(words=vocab,scores=results),indent=1)+'\n')
    print('SCENE WORDS',len(vocab))
if __name__=='__main__':score()
