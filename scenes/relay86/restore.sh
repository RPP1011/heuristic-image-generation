#!/bin/bash
set -eu
source env.sh
python restore.py
python probe.py render --restore
(
 cd restored
 cp ../aesthetic.pth .
 ../gpu/bin/python ../judge.py clip focus
 ../gpu/bin/python ../contact_judge.py focus
 cp focus_scores.json ../restored_edit_scores.json
 cp focus_contact.json ../restored_edit_contact.json
)
python probe.py report --restore
echo RESTORED
