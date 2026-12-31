#!/usr/bin/env bash
# Run from a scratch directory in pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime
# on a CUDA GPU. The detector checkpoint and CLIP cache are separate.
set -euo pipefail
export PIP_DISABLE_PIP_VERSION_CHECK=1
export MPLBACKEND=Agg

python - <<'PY'
import hashlib, pathlib, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
import torch

assert torch.__version__.split("+")[0] == "2.0.1" and torch.version.cuda == "11.7"
assert torch.cuda.is_available()
print(sys.version, torch.__version__, torch.cuda.get_device_name())
revision = "af4902f24d3ca90ebbb446dd9891a59e0f82725f"
files = {
    "evaluation/evaluate_images.py": "c0fdeb8315f7d3ed72b56f466652afba5216f854109c6eeea339f9982474ea46",
    "evaluation/object_names.txt": "608f6a0e5c8ca1c7a92b818430141fe268c85b7930b50f4160f1d65893b5bacd",
    "evaluation/summary_scores.py": "302212beb80359b03fde980f4a71e76e44e41969bd917af6345310a715761aae",
    "prompts/evaluation_metadata.jsonl": "5c48e0813e812e3c373fa5c8ed07a8f0a483be30272b4427b0559c8048e67c13",
}
def get(name):
    path = pathlib.Path("geneval", name)
    url = f"https://raw.githubusercontent.com/djghosh13/geneval/{revision}/{name}"
    source = urllib.request.urlopen(url, timeout=60).read()
    if hashlib.sha256(source).hexdigest() != files[name]:
        raise ValueError(f"Unverified GenEval source {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(source)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(get, files))
PY

python -m pip install --no-cache-dir \
    numpy==1.23.5 scipy==1.10.1 pandas==1.5.3 Pillow==9.5.0 \
    matplotlib==3.7.5 scikit-learn==1.2.2 pycocotools==2.0.8 \
    opencv-python-headless==4.7.0.72 yapf==0.33.0 addict==2.4.0 \
    packaging==23.2 pyyaml==6.0.2 terminaltables==3.1.10 \
    mmdet==2.28.2 open-clip-torch==2.20.0 timm==0.9.2 \
    huggingface-hub==0.19.4 'setuptools<81' 'protobuf<4'
# Use the headless OpenCV wheel above. CLIP Benchmark's unused captioning
# dependencies would pull in a conflicting Torch <2 requirement.
python -m pip install --no-cache-dir --no-deps --only-binary=:all: \
    -f https://download.openmmlab.com/mmcv/dist/cu117/torch2.0.0/index.html \
    mmcv-full==1.7.2 clip-benchmark==1.4.0
python - <<'PY'
import pathlib, torch, mmcv, mmdet, open_clip
from mmcv.ops import nms
from mmdet.apis import init_detector, inference_detector
from clip_benchmark.metrics import zeroshot_classification
config = pathlib.Path(mmdet.__file__).parent / ".mim/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"
assert config.is_file(), config
mmcv.Config.fromfile(str(config))
nms(torch.tensor([[1., 1., 2., 2.]],device="cuda"), torch.ones(1,device="cuda"), 0.5)
pathlib.Path("geneval/config_path.txt").write_text(str(config)+"\n")
print("GenEval scorer dependencies verified", mmcv.__version__, mmdet.__version__, config)
PY
# python geneval/evaluation/evaluate_images.py IMAGES --outfile results.jsonl \
#   --model-config "$(cat geneval/config_path.txt)" --model-path WEIGHTS
# python geneval/evaluation/summary_scores.py results.jsonl
