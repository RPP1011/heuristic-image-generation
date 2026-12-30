"""External Mask2Former detections for the paired scenes. No prompt input."""
from pathlib import Path
import json
import mmdet
from mmdet.apis import init_detector,inference_detector
from time import perf_counter

net='mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco'
cfg=Path(mmdet.__file__).parent/'.mim/configs/mask2former'/(net+'.py')
model=init_detector(str(cfg),str(net+'.pth'),device='cuda')
methods=['reference','plan','rules','learned','flat','legacy']
start=perf_counter()
results={}
for m in methods:
    for i in range(40):
        for j in range(2):
            key=f'{i:02d}-{j}'
            path=Path(f'out/{m}/{key}.png')
            if not path.exists():continue
            boxes,_=inference_detector(model,str(path))
            record={}
            for name,options in zip(model.CLASSES,boxes):
                if len(options):
                    best=max(options,key=lambda r:r[-1])
                    if best[-1]>=.10:
                        record[name]=best.tolist()
            results[m+'/'+key]=record
    print(m,len(results),perf_counter()-start,flush=True)
Path('detections.json').write_text(json.dumps(results)+'\n')
