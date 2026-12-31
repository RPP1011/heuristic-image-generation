export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../motif:$PWD/../cutwork87${PYTHONPATH:+:$PYTHONPATH}"
if [ ! -e sources.json ];then
  python -m zipfile -e ../vista65/kit.zip runtime
  for f in sources extra_sources;do ln -sfn runtime/$f.json "$f.json";done
fi
