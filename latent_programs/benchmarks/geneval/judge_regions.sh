#!/usr/bin/env bash
# Disjoint symlinks partition the input. The evaluator and its defaults are unchanged.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=1 MPLBACKEND=Agg
folder=${1:-cache/trial1}
mkdir "$folder"/part{0,1}
python - "$folder" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
for sub in sorted((root / "images").iterdir()):
    (root / f"part{int(sub.name)%2}" / sub.name).symlink_to(sub.resolve(), target_is_directory=True)
PY
for i in 0 1; do
    python -u geneval/evaluation/evaluate_images.py "$folder/part$i" \
        --model-config "$(cat geneval/config_path.txt)" --model-path models \
        --outfile "$folder/part$i.jsonl" > "$folder/part$i.log" 2>&1 &
    pid[i]=$!
done
wait "${pid[0]}"
wait "${pid[1]}"
cat "$folder"/part{0,1}.jsonl > "$folder/results.jsonl"
python geneval/evaluation/summary_scores.py "$folder/results.jsonl" | tee "$folder/summary.txt"
python benchmarks/geneval/check_results.py "$folder/results.jsonl" --out "$folder" > "$folder/audit.json"
cat "$folder/audit.json"
