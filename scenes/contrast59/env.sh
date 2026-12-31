# Source inside scenes/contrast59
export PYTHONPATH="$PWD/../graft58:$PWD/../pivot57:$PWD/../stencil:$PWD/../splice55:$PWD/../motif${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for f in motif.zip selected.json sources.json contributors.json;do ln -sfn ../motif/$f $f;done
for f in outlines.zip fabric.zip wardrobe.json;do ln -sfn ../stencil/$f $f;done
for f in names.json choices.json extra_sources.json inferred.json;do ln -sfn ../graft58/$f $f;done
for spec in splice55/atlas.zip graft58/regions.zip;do
    f=${spec#*/}
    if [ ! -s "$f" ];then
        if [ -s ../"$spec" ];then ln -sfn ../"$spec" "$f"
        elif [ -f ../"$spec".00 ];then cat ../"$spec".[0-9][0-9] > "$f".tmp && mv "$f".tmp "$f" || return 1
        else ln -sfn ../"$spec" "$f";fi
    fi
done
