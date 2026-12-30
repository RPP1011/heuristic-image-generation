#!/bin/bash
set -eu
mkdir -p evaluation
for f in evaluate_images.py summary_scores.py object_names.txt; do
 curl -fsSL --retry 3 "https://raw.githubusercontent.com/djghosh13/geneval/main/evaluation/$f" -o "evaluation/$f"
done
curl -fsSL --retry 3 https://raw.githubusercontent.com/djghosh13/geneval/main/prompts/evaluation_metadata.jsonl -o ge.jsonl
net=mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco
curl -fsSL --retry 3 "https://download.openmmlab.com/mmdetection/v2.0/mask2former/$net/${net}_20220504_001756-743b7d99.pth" -o "$net.pth"
sha256sum "$net.pth" evaluation/* ge.jsonl
