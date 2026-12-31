# Where does the word signal survive?

We already saw the generated pictures and the gesture results. This is
a diagnostic of existing frozen scenes. It must never select the images
or contribute weights to them. Keep the new shard 17 out entirely.

Use an independent reference for the readout. All 7,261 pointed patches
from the three development panels have different photo IDs from the
generator sources. For each of 80 words average their normalized
features as in [the fast control](means.py). Normalize on the original
words within those panels. Test all 520 draws of each generator in the
comparison, including all 16 lesson words. No new human judgments,
no masks and no new fits to generated pictures. Unequal sample counts
and domain shift limit this diagnostic.

Take the actual parent center from the quantized scene for each subject,
rounded to a cell as for a gesture. Use the RGB alone at that location
for scoring. Compare these four programs using the shared renderer.

1. Full scene from the stored PNG.
2. Delete all subject groups, retaining the same background and query
   positions. This tests setting and location information together.
3. Delete the setting, replacing it with constant mid-grey. Retain all
   subject groups, coordinates, overlap and appearance.
4. With the same mid-grey, permute whole material tuples (color, gain,
   motif) inside each subject with a fixed seed per trial and occurrence.
   Retain every position, opacity and shape. This breaks spatial
   arrangement of appearance while keeping its marginal distribution.

For each of the 320 single prompts compare the target score to each
of the other 79 words, giving ties half credit. Report mean relative
rank, top one and top five by word and by original or lesson group,
with paired word bootstrap intervals. For the 200 pair scenes report
correct vs exchanged assignment of both supplied words. Keep each
pair and its reversal together, resample the 100 pairs. Use 4,000
draws and the same seed as the pairing study. Show full, setting,
subject and scrambled views. These results test which cues are
readable by the patch score. They cannot establish recognition,
part discovery or parity. In particular a failure to distinguish
scrambled material could be a weakness of the readout itself.
