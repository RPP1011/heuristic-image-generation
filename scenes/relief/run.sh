set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python batch.py
(cd out && sha256sum */*.png)>hashes.txt
sprint/bin/python ../relations/score.py
sprint/bin/python ../support/detect.py
echo DONE
