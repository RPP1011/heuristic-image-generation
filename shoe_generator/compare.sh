#!/bin/bash
set -eu
node examples.cjs
convert -size 900x525 xc:'#f6f4ef' -font DejaVu-Sans -fill '#34322f' -pointsize 22 -gravity NorthWest -draw "text 26,21 'Seed 123' text 275,21 '−2σ' text 515,21 '0' text 712,21 '+2σ'" -font DejaVu-Sans-Bold -pointsize 25 -draw "text 26,129 'Heels' text 26,355 'Sneakers'" -font DejaVu-Sans -pointsize 21 -draw "text 26,165 'Style 26' text 26,195 'PC 1' text 26,391 'Style 20' text 26,421 'PC 2'" base.png
y=66
for series in pc10 pc01; do
 x=187
 for axis in left zero right; do
  convert base.png \( -size 64x64 -depth 8 rgba:${series}${axis}.rgba -sample 216x216 \) -geometry +$x+$y -composite base.png
  x=$((x+230))
 done
 y=$((y+228))
done
mv base.png directions.png
