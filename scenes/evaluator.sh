#!/bin/bash
# Separate environment for the external benchmark only. Python 3.10, CUDA GPU.
set -eu
python -m venv judge
source judge/bin/activate
pip install -q --upgrade pip
pip install -q 'numpy==1.26.4' 'pillow==10.4.0' 'opencv-python-headless==4.10.0.84' 'scipy<1.16' pandas scikit-learn
pip install -q 'torch==1.13.1+cu117' 'torchvision==0.14.1+cu117' --extra-index-url https://download.pytorch.org/whl/cu117
pip install -q 'mmcv-full==1.7.1' --only-binary mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html 'numpy<2' 'opencv-python==4.10.0.84'
pip install -q 'mmdet==2.28.2' 'open-clip-torch==2.20.0' 'timm==0.9.12' 'huggingface-hub<1' 'numpy<2' 'yapf==0.40.1'
pip install -q --no-deps 'clip-benchmark==1.6.1'
python -c 'import torch,mmcv.ops,mmdet,open_clip; print(torch.cuda.is_available(),torch.cuda.get_device_name())'
