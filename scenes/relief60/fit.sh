#!/bin/bash
set -eu
source env.sh
for spec in splice55/atlas.zip graft58/regions.zip;do
    f=${spec#*/}
    if [ -s ../"$spec" ];then ln -sfn ../"$spec" "$f"
    else cat ../"$spec".[0-9][0-9] > "$f".tmp && mv "$f".tmp "$f";fi
done
ln -sfn ../motif/motif.zip motif.zip
grep -E '  (atlas|regions|motif)\.zip$' ../contrast59/frozen.txt |sha256sum -c -
python -u compile.py