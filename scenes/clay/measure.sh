set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while [ -f external.pending ] || [ -f people.pending ]; do sleep 2; done
sprint/bin/python time_reference.py
python sample.py --replay
python smoke.py
python topology.py
python binding.py
python analyze.py
echo DONE
