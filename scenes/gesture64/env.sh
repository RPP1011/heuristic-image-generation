export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ ! -f runtime/space.py ];then python -m zipfile -e ../scope63/kit.zip runtime;fi
export PYTHONPATH="$PWD/runtime:$PWD/../motif${PYTHONPATH:+:$PYTHONPATH}"
for f in names catalog selected sources extra_sources geometry;do ln -sfn runtime/$f.json "$f.json";done
for f in vectors strokes;do ln -sfn ../relief60/$f.zip "$f.zip";done
ln -sfn ../parts61/parts.zip parts.zip