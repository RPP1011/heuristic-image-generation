set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python confirm.py
cd confirm
for f in sprint-weight aesthetic.pth;do if [ ! -e "$f" ];then ln -s "../$f" "$f";fi;done
../sprint/bin/python -u ../../context/reference_run.py >ref.log 2>&1
(cd out && sha256sum */*.png)>hashes.txt
../sprint/bin/python ../../relations/score.py
../sprint/bin/python ../detect.py
mkdir -p archive
tar czf - scores.json detections.json traces.jsonl hashes.txt reference_run.jsonl ref.log | split -b490000 -d --additional-suffix=.chunk - archive/c
echo DONE
