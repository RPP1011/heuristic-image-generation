set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sprint/bin/python time_reference.py
python sample.py --replay
python smoke.py
python novelty.py
python geometry.py
python binding.py
python analyze.py
echo DONE
