#!/bin/bash
set -eu
source env.sh
python probe.py render
(
 cd locked
 cp ../aesthetic.pth .
 ../gpu/bin/python ../judge.py clip focus
 ../gpu/bin/python ../contact_judge.py focus
 cp focus_scores.json ../edit_scores.json
 cp focus_contact.json ../edit_contact.json
)
python probe.py report
echo PROBED
