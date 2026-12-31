#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p confirm
cp plan.py motif.py press.py mathops.py scenery.py trial.py plates.py motif.zip press.zip exclude.json confirm/
cd confirm
ln -sfn ../anno.zip anno.zip
ln -sfn ../parti.tsv parti.tsv
python ../confirm.py
python ../targets.py
sha256sum motif.zip press.zip motif.py press.py mathops.py plan.py scenery.py holdout.json > frozen.txt
echo FROZEN
python -u trial.py motif
python -u plates.py press
echo LOCAL
if [ -f ../more.log ];then until grep -q SUCCESS ../more.log;do sleep 2;done;fi
ln -sfn ../sprint-weight sprint-weight
../gpu/bin/python -u ../reference.py
python -c 'import sys;sys.path.append("..");import join;join.names=["motif","press","reference"];join.main()'
cp ../{aesthetic.pth,credits.json,sources.json} .
ln -sfn ../cache cache
../gpu/bin/python -u ../judge.py clip fresh
../gpu/bin/python -u ../judge.py detect fresh
../gpu/bin/python -u ../reuse.py
echo SUCCESS
