#!/bin/bash
# Isolated external reference only. Never imported into generation.
set -eu
python -m venv sprint
source sprint/bin/activate
pip install --no-cache-dir -q --upgrade pip
pip install --no-cache-dir -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install --no-cache-dir -q 'diffusers==0.35.2' 'transformers==4.56.2' 'accelerate==1.10.1' 'huggingface-hub==0.35.3' sentencepiece protobuf beautifulsoup4 ftfy
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 python -c "
from huggingface_hub import snapshot_download
snapshot_download('Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers',
                  revision='19683c58b7ea290e55cedd8950ae1d86ada7ef96',
                  local_dir='sprint-weight',max_workers=3)"
