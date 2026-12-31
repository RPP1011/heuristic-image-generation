#!/bin/bash
set -eu
source env.sh
mkdir -p probe/isolated
ln -sfn "$PWD/objects_scored.json" probe/objects_scored_base.json
for f in trees.zip catalog.json names.json geometry.json selected.json axis.json poses.zip fields.zip atlas.zip regions.zip vectors.zip strokes.zip parts.zip holdout.json natural.json codes.json modes.json natural_tessera.json fresh_tessera.json;do
 ln -sfn "$PWD/$f" probe/$f
done
cd probe
cp objects_scored_base.json objects_scored.json
python ../probe.py build
../gpu/bin/python ../probe.py evaluate
echo PROBED
