"""Independent audit only. Does not supply features to any generator."""
from pathlib import Path
import hashlib
from urllib.request import urlretrieve
import json
from PIL import Image
import torch
import open_clip
import numpy as np


def main():
    prompts = json.loads(Path('prompts.json').read_text())
    plans = json.loads(Path('plans.json').read_text())
    records = json.loads(Path('training.json').read_text())
    names = ['context','studio','matched','reference', 'sketch','texture']
    model,_,preprocess = open_clip.create_model_and_transforms(
        'ViT-B-32-quickgelu',pretrained='openai',device='cuda')
    model.eval()
    weights = Path('aesthetic.pth')
    if not weights.exists():
        urlretrieve('https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_b_32_linear.pth', weights)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != 'c7b14cead230694acc7b9447974d3cad78003c72da032e402a303b6c2429e85f':
        raise ValueError('Unexpected aesthetic predictor version')
    head = torch.load(weights, map_location='cpu', weights_only=True)
    tokenizer = open_clip.get_tokenizer('ViT-B-32-quickgelu')
    paths = {}
    sources = {}
    for key, p in plans.items():
        for method in names:
            if 'error' not in p or method == 'reference':
                paths[(key,method)] = Path('out')/method/(key+'.png')
        if 'error' in p:
            continue
        subjects = [r['source'] for r in p['foreground']]
        sources[key] = (subjects, p['backgrounds'])
        for i in subjects+p['backgrounds']:
            paths[i] = Path('bank')/records[i]['image']
    with torch.inference_mode():
        tokens = tokenizer([p['text'] for p in prompts]).to('cuda')
        texts = model.encode_text(tokens,normalize=True).cpu().numpy()
        embeddings = {}
        keys = list(paths)
        for start in range(0,len(paths),32):
            part = keys[start:start+32]
            images = []
            for k in part:
                with Image.open(paths[k]) as im:
                    images.append(preprocess(im.convert('RGB')))
            vec = model.encode_image(torch.stack(images).to('cuda'),normalize=True)
            embeddings.update(zip(part,vec.cpu().numpy()))
    scores = []
    for key in plans:
        number = int(key[:2])
        for method in names:
            if (key,method) not in embeddings:
                continue
            vec = embeddings[key,method]
            sim = texts @ vec
            aesthetic = float(head['weight'][0].numpy()@vec + head['bias'][0].item())
            out = dict(key=key, method=method, aesthetic=aesthetic, alignment=float(sim[number]),
                       rank=int(1+(sim>sim[number]).sum()))
            if key in sources:
                obj, bg = sources[key]
                for kind, ids in [('foreground',obj), ('background',bg)]:
                    out[kind] = max(float(vec@embeddings[i]) for i in ids)
            if key.endswith('0'):
                out['seed_distance'] = 1-float(vec@embeddings[key[:3]+'1',method])
            scores.append(out)
    Path('scores.json').write_text(json.dumps(scores,indent=2)+'\n')
    print('scored',len(scores))


if __name__ == '__main__':
    main()
