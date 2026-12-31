#!/bin/bash
set -eu
source env.sh
python exchange.py render
(
 cd exchange
 cp ../aesthetic.pth .
 ../gpu/bin/python ../judge.py clip focus
 ../gpu/bin/python ../judge.py detect focus
 cp focus_scores.json ../exchange_scores.json
 cp focus_boxes.json ../exchange_boxes.json
)
python exchange.py report
echo EXCHANGED
