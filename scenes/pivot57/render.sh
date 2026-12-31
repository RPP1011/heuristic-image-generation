#!/bin/bash
set -eu
source env.sh
sha256sum -c frozen.txt
sha256sum fabric.zip outlines.zip places.zip wardrobe.json atlas.zip motif.zip > appearance.txt
for group in focus natural fresh;do
    pids=()
    arms='straight stencil center apart pivot'
    if [ "$group" = fresh ];then arms='straight stencil pivot context wash';fi
    if [ "$group" = natural ];then arms="$arms context wash";fi
    for arm in $arms;do
        python -u trial.py "$group" "$arm" &
        pids+=("$!")
    done
    for pid in "${pids[@]}";do wait "$pid";done
done
echo RENDERED
