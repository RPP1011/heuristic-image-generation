#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum fit86.py actions.npz relay.py contact86.py folio.py pigment.py joint_fit.py joints.json stage84.py select84.py atmosphere.py plates.py plates.json plates.zip runtime/scenery.py ground.py mend.py links.json hosts.json ownership.json consensus.py consensus_fit.py support.json enact.py motion.py learn.py verbs.npz lexicon.json focus.json tailor.py drape.py bodies.npz bodyfit.py context.py neighbors.py corpus.npz runtime/vista.py runtime/gesture.py alloy.py prepare.py runtime/stream.py trial.py fit.py framing.py modes.json fields.zip poses.zip geometry.json catalog.json parts.zip strokes.zip vectors.zip holdout.json natural.json > frozen.txt
pids=()
for m in ground folio pose paired aligned relay;do
 python -u trial.py "$m" &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
echo RENDERED
