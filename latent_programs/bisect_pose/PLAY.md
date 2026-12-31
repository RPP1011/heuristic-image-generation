# Find the missing level

Open [the inspector](run/bisect_pose/inspect.html) in a current browser.
It runs entirely offline. Choose **Set all**, then turn one switch off.
The lower zebra is group 3. Change X, Y, rotation or scale, or choose
**Move region** and select a cell. Save JSON before changing experiments.
Try the bird as a counterexample. Switches compare stored programs.
All geometry edits run through the decoder in the page.

## Replay with Python 3.12

Run in the extracted folder. If needed, install dependencies with
`python3 -m pip install -r contours/requirements.txt`.

```bash
sha256sum -c SHA256SUMS
python3 -m bisect_pose.write zebra --out ordinary
python3 -m bisect_pose.write zebra --swap 11 --out both
python3 -m bisect_pose.write zebra --swap 11 --role lower --out lower
python3 -m bisect_pose.write airplane --direct --out written
python3 -m bisect_pose.write airplane --layers 0100 --out placed
python3 -m discovery.editor --state run/bisect_pose/states/zebra-order-02.json --png new-priority.png
```

The writer accepts an existing noun and uses “a red [noun] above a
blue [noun]” at seed 1049 by default. Replace the noun or use
`--seed 2671`. The two digits of `--swap` specify opacity with links
and the material grid. Choose the donor with `--pose 0`. The four
digits of `--layers` replace setting, placement, pose and color with
the written choices. **--direct** uses the first learned pose twice
and skips text planning, regardless of seed. Each command saves
image.png and state.json. The [general generator](claims/STUDIO.md)
also takes other colors and relations.

## What is included

- [Zebra and bird](run/bisect_pose/comparison.png), [source order](run/bisect_pose/registration.png), [identical pixels](run/bisect_pose/airplanes.png) and [motion](run/bisect_pose/motion.png).
- The decoder, shared numerical weights, all 80 terms, learned poses,
  experimental state files and study metrics. No original photos,
  training cache or evaluation masks. The weight experiment is available
  as saved states and interactive switches. Refitting those weights
  requires the repository and original observations.
- Files in run/bisect_pose/states are complete scene programs. Use
  Open JSON to edit one. The inspector numbers describe the stored
  comparison, before manual edits. The 80-word panel measures color
  and relative order. It does not measure object recognition.
