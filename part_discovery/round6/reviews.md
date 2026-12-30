# Open-ended AI reviews

Three fresh AI reviewers, one panel per reviewer. Each was given only a panel path and asked to identify the object or scene in each row without a target category. These are row-level qualitative judgments. Confidence is self-reported. The same model family reviewed all panels. A single reviewer per panel cannot measure population recognition. The ordered labels and confidence are transcribed below. See key0.json, key1.json and key2.json for method IDs. Letter order changes between panels.

| Row | Full draws 1–4 | Filled sites, draws 1–4 | Upper strip only, draws 5–8 |
|---|---|---|---|
| A | Passenger car, high | Unclear, low | Curved masonry or arch, low |
| B | Car, medium | Unclear, low | Dense foliage, low |
| C | Sports coupe, high | Car, medium | Tangled branches or wires, low |
| D | Unclear, low | Car, medium | Vegetation beside a railing, low |
| E | Parked vehicles, low | Sedan, high | Car roof and windows, high |
| F | Passenger car, high | Unclear, low | Vertical tree trunks or building facade, low |
| G | Unclear, low | Unclear, low | Car seen from the side, medium |
| H | Bicycles, low | Car, medium | Fallen branches in woodland, low |
| I | Car, medium | Bicycle, low | Waterfall or bright vertical streaks, low |
| J | Roadside railing, low | Unclear, low | Car against a wooded background, medium |
| K | Sedan, high | Unclear, low | Car roof and side windows, high |
| L | — | — | V-shaped valley or converging slopes, low |
| M | — | — | Car seen from the side, high |
| N | — | — | Angled building facade, medium |
| O | — | — | Rocky or leafy ground, low |

On the first panel all three principal methods and all three direction controls drew car labels. After filling the two local sites using OpenCV inpainting, all three methods and one of their three direction controls drew car labels. The filled areas still signal the site locations. A later exploratory assessment used only rows 0–38 of different draws, a uniform crop above the two filled regions. The three methods, subtype appearance baseline and fused model all drew car labels. None of the five corresponding controls did. Five other relationships are distractors, not independent negative controls. These observations do not show a gain over the subtype appearance baseline.
