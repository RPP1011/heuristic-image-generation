#!/bin/bash
set -eu
source env.sh
python pigment.py extra &
a=$!
python pigment.py natural &
b=$!
wait "$a"
wait "$b"
for g in natural extra;do
 (cd "study/$g";../../gpu/bin/python -u ../../judge.py clip natural)
done
echo FOLLOW
