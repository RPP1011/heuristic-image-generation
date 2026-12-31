# Run from scenes/scope63
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ ! -f runtime/stream.py ];then python -m zipfile -e ../stream62/kit.zip runtime;fi
export PYTHONPATH="$PWD/runtime:$PWD/../motif${PYTHONPATH:+:$PYTHONPATH}"
for f in names catalog selected sources extra_sources;do ln -sfn runtime/$f.json "$f.json";done
for f in holdout focus fresh_targets;do ln -sfn ../stream62/$f.json "$f.json";done
for f in vectors strokes;do ln -sfn ../relief60/$f.zip "$f.zip";done
ln -sfn ../parts61/parts.zip parts.zip