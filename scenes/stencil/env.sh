# Source inside scenes/stencil
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/../splice55:$PWD/../motif${PYTHONPATH:+:$PYTHONPATH}"
for f in motif.zip selected.json sources.json contributors.json; do ln -sfn ../motif/$f $f; done
if [ ! -f atlas.zip ];then
    if [ -f ../splice55/atlas.zip ]; then ln -s ../splice55/atlas.zip atlas.zip
    else cat ../splice55/atlas.zip.0{0,1,2} > atlas.zip; fi
fi
