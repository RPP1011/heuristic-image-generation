"""Independent appearance audit. The generation scripts never read these measurements."""
import io,sys,base64,json,zipfile,hashlib
from pathlib import Path
from report import read,interval
import numpy as np

# Contrast prompts specified before evaluation. Natural applicability depends on category.
CONTRASTS=[
    ('standing','seated','standing','sitting','cat dog bear bird'),
    ('standing','lying','standing','lying down','cat dog horse cow sheep zebra giraffe bear'),
    ('near','far','seen close up','seen in the distance','dog cat bird bear horse airplane train bus car truck'),
    ('front','side','seen from the front','seen from the side','car bus truck airplane train dog cat horse cow zebra giraffe'),
    ('side','back','seen from the side','seen from behind','car bus truck train bicycle dog cat horse cow zebra'),
    ('open','closed','open','closed','book laptop suitcase oven microwave'),
    ('airborne','parked','in flight','parked on the ground','airplane')]
def groups():
    for c,d,s,t,names in CONTRASTS:
        for name in names.split():
            yield name,c,d,[f'a photo of a {name} {phrase}' for phrase in [s,t]]

def measure():
    from PIL import Image
    import torch,open_clip
    with zipfile.ZipFile('../perch/perch.zip') as z:raw=z.read('perch.html')
    assert hashlib.sha256(raw).hexdigest()=='e91e829367f3fc8e75655c5d9fa5301d3aab932aff59e703a75e2b36ce2a9b17'
    ranks=json.loads(raw.decode().split('bank.ranks=',1)[1].split(';',1)[0])
    names=sorted(ranks)
    model,_,prep=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    # Standardize background, object extent, pose angle and palette for this diagnostic.
    def pic(item):
        ratio=item['ratio']
        code=np.frombuffer(base64.b64decode(item['field']),'B').reshape(128,128)
        tile=Image.fromarray(np.where(code==0,188,code).astype('uint8'))
        size=(round(192*min(1,ratio)),round(192*min(1,1/ratio)))
        im=Image.new('L',(224,224),188)
        im.paste(tile.resize(size,Image.Resampling.BILINEAR),tuple((224-v)//2 for v in size))
        return prep(im.convert('RGB'))
    pics=[pic(item) for k in names for view in ranks[k] for item in view]
    tests=list(groups())
    prompts=['a photo of a '+k for k in names]+[p for k,c,d,a in tests for p in a]
    with torch.inference_mode():
        tokens=open_clip.get_tokenizer('ViT-B-32-quickgelu')(prompts).cuda()
        text=model.encode_text(tokens,normalize=True)
        feats=torch.cat([model.encode_image(torch.stack(pics[i:i+32]).cuda(),normalize=True) for i in range(0,336,32)])
        scores=(feats@text.T).cpu().numpy()
    out={'recognition':{},'pose':[]}
    for j,name in enumerate(names):
        mat=scores[6*j:6*j+6,:56]
        out['recognition'][name]=dict(correct=(mat.argmax(1)==j).astype(int).tolist(),cosine=mat[:,j].tolist())
    for i,(k,c,d,a) in enumerate(tests):
        j=names.index(k)*6
        s=scores[j:j+6,56+2*i:58+2*i]
        out['pose'].append([k,c,d,(s[:,0]-s[:,1]).tolist()])
    Path('isolated.json').write_text(json.dumps(out,separators=(',',':'))+'\n')

def summary():
    db=read('model')['groups'];raw=read('isolated')
    names=sorted(db)
    soft=lambda z:np.exp(z-z.max())/np.exp(z-z.max()).sum()
    quality=lambda k:np.array([r['quality'] for r in db[k]])
    rank=[]
    for k in names:
        row=np.array(raw['recognition'][k]['correct'])
        q=quality(k)
        rank.append([row.mean(),soft(q/.75)@row,row[q.argmax()],row.max()])
    a=np.array(rank)
    print('class accuracy, uniform / quality-weighted / highest quality / oracle',a.mean(0))
    print('quality-weighted minus uniform',interval(a[:,1]-a[:,0],np.arange(56)))
    changes=[];cats=[]
    for k,c,d,margin in raw['pose']:
        def w(c):return soft((quality(k)+1.4*np.array([r['cues'][c] for r in db[k]]))/.75)
        changes.append(float((w(c)-w(d))@margin))
        cats.append(names.index(k))
    print('pose margin shift',len(changes),'contrasts, positive',sum(x>0 for x in changes),
          'unchanged',sum(x==0 for x in changes),interval(np.array(changes),np.array(cats)))
if __name__=='__main__':
    if '--measure' in sys.argv:measure()
    summary()
