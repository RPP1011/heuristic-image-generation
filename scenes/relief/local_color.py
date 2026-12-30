"""External check. Is the intended color closer than the foil on the detected subject?"""
from pathlib import Path
import sys,json,numpy as np
from build import packed
from analyze import summary,read

# Fixed CSS sRGB swatches. No sampling of the renderer's own palette.
swatches=dict(red='ff0000',green='008000',blue='0000ff',yellow='ffff00',
              orange='ffa500',black='000000',white='ffffff',brown='a52a2a')
def lab(rgb):
    c=np.asarray(rgb,dtype=np.float64)/255
    c=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
    xyz=c@np.array([[.4124564,.2126729,.0193339],[.3575761,.7151522,.119192],
                    [.1804375,.072175,.9503041]])/[.95047,1,1.08883]
    x,y,z=np.where(xyz>.008856,np.cbrt(xyz),7.787*xyz+16/116).T
    return np.stack([116*y-16,500*(x-y),200*(y-z)],axis=-1)

def extract():
    import torch
    from PIL import Image
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2,MaskRCNN_ResNet50_FPN_V2_Weights
    from torchvision.transforms.functional import to_tensor
    w=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    classes=w.meta['categories']
    model=maskrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
    with packed('archive') as a:
        det=json.load(a.extractfile('detections.json'))
    targets=read('targets')
    prompts=read('prompts')
    colors=[next(t for t in p['text'].split() if t in swatches) for p in prompts[:32]]
    samples={k:lab(list(bytes.fromhex(v))) for k,v in swatches.items()}
    out={}
    with torch.inference_mode():
        for folder in sorted(Path('out').iterdir()):
            files=sorted(folder.glob('*.png'))
            for start in range(0,64,3):
                # Retain exact batch sequence, including prompts past the last pair.
                batch=files[start:start+3]
                imgs=[Image.open(f).convert('RGB') for f in batch]
                pred=model([to_tensor(im).cuda() for im in imgs])
                for f,im,r in zip(batch,imgs,pred):
                    i=int(f.stem[:2])
                    if i>=32:continue
                    name=targets[i]['objects'][0]
                    key=folder.name+'/'+f.stem
                    score=det[key].get(name,[0])[0]
                    item=out[key]=dict(subject=name,color=colors[i],foil=colors[i^1],confidence=score)
                    if score<.5:continue
                    j=r['labels'].tolist().index(classes.index(name))
                    assert abs(float(r['scores'][j])-score)<1.e-4
                    pixels=np.asarray(im)[r['masks'][j,0].cpu().numpy()>=.5]
                    if not len(pixels):continue
                    x=lab(pixels)
                    dist=lambda t:np.linalg.norm(x-samples[t],axis=1)
                    d=dist(colors[i^1])-dist(colors[i])
                    item.update(size=len(d),support=float(np.mean(d>0)),median=float(np.median(d)))
            print(folder,flush=True)
    assert len(out)==384
    Path('color_masks.json').write_text(json.dumps(out,indent=1)+'\n')

def report():
    data=read('color_masks')
    by={}
    metrics={}
    for method in sorted({k.split('/')[0] for k in data}):
        rows=[data[f'{method}/{i:02d}-{s}'] for i in range(32) for s in (0,1)]
        wins=np.array([v.get('median',0)>0 for v in rows]).reshape(16,2,2)
        by[method]=wins.mean((1,2))
        metrics[method]=dict(found=sum('median' in r for r in rows),correct=int(wins.sum()),
            both=int(wins.all(axis=1).sum()),rate=summary(by[method]))
    for b in ['directed','reference']:
        metrics['joint_minus_'+b]=summary(by['joint']-by[b])
    print(metrics)
    Path('color_report.json').write_text(json.dumps(metrics,indent=2)+'\n')

if __name__=='__main__':
    if '--extract' in sys.argv:extract()
    report()
