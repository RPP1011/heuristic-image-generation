#!/bin/bash
set -eu
source env.sh
python factor.py render sculpt &
p=$!
python factor.py render atelier
wait "$p"
python factor.py setup
(
 cd factor
 for g in natural fresh;do
   ../gpu/bin/python ../judge.py clip "$g"
   ../gpu/bin/python ../judge.py detect "$g"
 done
 ../gpu/bin/python ../keypoints.py
)
python factor.py archive
python factor.py report
echo FACTOR
