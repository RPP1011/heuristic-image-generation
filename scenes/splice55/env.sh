# Source from scenes/splice55. Keep the GPU Python environment separate.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/../motif${PYTHONPATH:+:$PYTHONPATH}"
for f in motif.zip press.zip selected.json sources.json contributors.json; do
    ln -sfn ../motif/$f $f
done
if [ ! -f atlas.zip ] && [ -f atlas.zip.00 ]; then
    cat atlas.zip.00 atlas.zip.01 atlas.zip.02 > atlas.zip
fi
