#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p isolated
cp plan.py mathops.py motif.py scenery.py motif.zip trial.py holdout.json isolated/
(
  cd isolated
  python -I -c 'import sys,runpy;sys.path.insert(0,".");sys.argv=["trial.py","motif"];runpy.run_path("trial.py",run_name="__main__")'
)
mkdir -p fresh
cp isolated/{programs,motif_time,motif_hashes}.json .
cp -r isolated/fresh/motif fresh/
if [ -f acquire.log ]; then until grep -q READY acquire.log;do sleep 2;done;fi
python relay.py
python -u control.py
echo TIMED
(
  cd isolated
  for style in mean flat continuous shape surface;do python trial.py "$style" & done
  wait
)
for style in mean flat continuous shape surface;do
  cp -r "isolated/fresh/$style" fresh/
  cp "isolated/${style}_hashes.json" "isolated/${style}_time.json" .
done
echo SUCCESS
