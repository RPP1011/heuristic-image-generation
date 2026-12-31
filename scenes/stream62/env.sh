# Source in scenes/stream62
export PYTHONPATH="$PWD/../parts61:$PWD/../relief60:$PWD/../contrast59:$PWD/../graft58:$PWD/../pivot57:$PWD/../stencil:$PWD/../splice55:$PWD/../motif${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for f in sources selected contributors;do ln -sfn ../motif/$f.json "$f.json";done
for f in extra_sources names;do ln -sfn ../graft58/$f.json "$f.json";done
for f in vectors.zip strokes.zip;do ln -sfn ../relief60/$f "$f";done
ln -sfn ../parts61/parts.zip parts.zip
ln -sfn ../parts61/weights.json weights.json
