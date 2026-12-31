# Source inside scenes/pivot57
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/../stencil:$PWD/../splice55:$PWD/../motif${PYTHONPATH:+:$PYTHONPATH}"
for f in motif.zip selected.json sources.json contributors.json; do ln -sfn ../motif/$f $f; done
if [ ! -s atlas.zip ];then
    if [ -f ../splice55/atlas.zip ]; then ln -sfn ../splice55/atlas.zip atlas.zip
    else cat ../splice55/atlas.zip.0{0,1,2} > atlas.zip.tmp && mv atlas.zip.tmp atlas.zip || return 1; fi
fi
for f in places.zip outlines.zip fabric.zip wardrobe.json focus.json;do
    if [ ! -f "$f" ];then ln -sfn ../stencil/"$f" "$f";fi
done
