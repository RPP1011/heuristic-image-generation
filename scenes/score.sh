#!/bin/bash
# GenEval. Only change data-loading concurrency and progress logging.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
source judge/bin/activate
sed -e 's/num_workers=4/num_workers=0/' -e '/full_results.append(result)/a\            if len(full_results)%100==0: print(len(full_results), time.time(), flush=True)' evaluation/evaluate_images.py > evaluation/progress.py
cfg=$(python -c 'from pathlib import Path; import mmdet; print(Path(mmdet.__file__).parent/".mim/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py")')
for name in "$@"; do
 python -u evaluation/progress.py "runs/$name" --model-config "$cfg" --outfile "$name.jsonl"
 python evaluation/summary_scores.py "$name.jsonl"
done
