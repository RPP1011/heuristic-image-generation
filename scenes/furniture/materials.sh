set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python batch.py --materials
cd materials
for f in prompts.json aesthetic.pth out/reference; do
 if [ ! -e "$f" ];then ln -s "$(realpath "../$f")" "$f"; fi
done
(cd out && sha256sum */*.png)>hashes.txt
../sprint/bin/python ../../relations/score.py
../sprint/bin/python ../../support/detect.py
mkdir -p archive
tar czf - scores.json detections.json traces.jsonl hashes.txt |split -b490000 -d --additional-suffix=.chunk - archive/m
echo DONE
