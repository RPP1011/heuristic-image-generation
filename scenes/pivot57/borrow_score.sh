#!/bin/bash
set -eu
source env.sh
cd extra
for g in focus natural;do
    ../gpu/bin/python -u ../../motif/judge.py clip "$g"
    ../gpu/bin/python -u ../../motif/judge.py detect "$g"
done
echo EXTRAS
