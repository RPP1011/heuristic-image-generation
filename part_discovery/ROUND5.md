# A recurring visual part that looks like a wheel

Edge-layout cluster 104 produced a recognizable local pattern. When two fresh AI reviewers saw different unlabelled panels, both independently used the word wheel for this group. A broader field separated a light-like pattern from two wheel-like groups. The learned generator samples from a narrow family of aligned grayscale appearances. It has no explicit representation of a tire, hub or vehicle and no model of how a wheel works. It does not generate entire scenes.

The original draws are frozen in each branch's draws.npz. The offline wheel_lab.html allows new draws from fitted weights and shows nearest examples. Both the initial discovery and the follow-up use analytic features and classical linear algebra only.

## What supervision entered

The archive pools the previously downloaded PACO-LVIS and COCO photographs. Membership is enriched for car and bicycle scenes due to earlier experiments. This is an important selection bias. All 2,401 photos have distinct IDs and JPEG hashes. Models learn from full training photos without names, target masks, position priors or geometry templates. Generic SIFT scale-space extrema and MSER regions propose local squares on the full image, which are normalized to 40 × 40 grayscale pixels. A whole object need not be centered in the photograph.

All four dictionaries learned from the same 285,815 windows from 1,600 photographs. Each generator took up to 32 high-confidence matches from separate training photos. There were 1,407 eligible groups with at least 20 matches. The first 16 draws for each group, 22,512 in total, were recorded before the groups were named. Only then did 358 separate annotated photos identify a likely wheel-related group per method. The follow-up with larger windows was designed after this step and uses the four selected group IDs. No mask was used to fit its parameters. The external annotation step is necessary to request the discovered pattern by name.

| Approach | Groups fitted | Selected ID | Naming hits | Car hits | Bicycle hits | Blind review A / B |
|---|---:|---:|---:|---:|---:|---|
| Spatial gradient layouts | 320 | 104 | 8 | 11 | 3 | wheel / wheel |
| Hierarchical words | 384 | 229 | 5 | 4 | 6 | wheel / bolt head |
| Cross-photo graph | 448 | 53 | 4 | 4 | 1 | headlight / button |
| Repeats within photos | 255 | 76 | 9 | 8 | 2 | headlight / coin |

Every column of hit counts uses 25 proposals, one per distinct photo, ranked by strength. A hit requires square-to-mask intersection over union of at least 0.20 against a connected component of the target annotation. Naming maximized mean overlap, which can give different rankings to hit count. Scores.json in round5 contains exact overlaps and indices. The subsequent 186 car and 257 bicycle photos were excluded from fitting and selection. Masks can miss wheels on other vehicles. Across all car windows, 295 of 33,283 met the threshold. Only 79 car and 199 bicycle photos had a qualifying proposal at all. These are positive-image retrieval results. They cannot measure general detection precision.

The three subagents implemented the first three methods, documented in their own folders. The additional repeat method finds nonoverlapping mutual best matches within a training photograph by brightness and edge similarity. It clusters their average descriptors into 256 spherical centers and assigns individual windows to them. It found 28,751 pairs. One cluster had too few distinct top members for fitting.

## How sampling works

Two alignment passes permit small shifts and scale changes. Each centered, contrast-normalized example becomes a 24 × 24 array of signed cosine coefficients. Principal component analysis gives a mean and six directions of variation. Sampling adds six independent zero-mean Gaussian coefficients scaled to 65% of their fitted standard deviations. Inverse transformation, a fixed brightness and contrast conversion and rounding produce a 40 × 40 output. There is no source image input or image retrieval in the sampling step. The rank and reduced sampling scale favor conservative variations. The mean already carries most of the layout.

The exploratory wider fit uses the top 128 distinct-photo training windows of each named cluster, doubles their field of view and applies the same alignment procedure. Three spherical clusters of the downsampled normalized appearance separate common surroundings. The wider fit uses 44 × 44 coefficients and 80 × 80 outputs. The three groups for 104 have 70, 33 and 25 photographs. A fresh blinded AI reviewer described them as a light, a car wheel, and a car wheel respectively. Those subgroups are exploratory, with no separate wider-view detection scores.

## Recognition and limitations

Panels 0 and 1 mixed the four selected groups with 12 random other groups. Different agents were asked for an open-ended label for each four-image set without a list of categories or target word. They saw separate draws 1–4 and 5–8. Group 104 was J and E respectively, and both ratings were high confidence. Panel 2 showed all twelve wider groups shuffled. The reviewer named both I and C as car wheels with high confidence. Images, position keys and reviewer summaries are included. The reviewers belong to the same AI model family. These are qualitative judgments, not a human study or an accuracy estimate.

The 16 original draws from 104 correlate strongly with each other, averaging 0.916 after brightness and contrast normalization. Their highest correlation to any raw discovery window was 0.964. The two wider wheel-like groups have average within-group correlations of 0.682 and 0.680. Their respective maxima against 128 aligned wide training views were 0.869 and 0.851. These checks bound simple copying in the tested pools. They cannot establish novel object design or pose generalization.

A separate evaluation-only linear probe uses normalized cell intensity and contrast, fitted on positive and negative proposals from the naming photos. Its threshold is the 99th percentile of zero-overlap naming examples. It flagged 15 of 16 draws from 104, zero of 16 after permuting spatial blocks, and one of 256 random-group draws. It also flagged 15 of 16 graph draws that blind reviewers called a headlight or button. This is a weak shape proxy. Its sensitivity was 27.8% for car windows and 1.0% for bicycle windows. Do not use it as a semantic judge. No probe scores feed model fitting or sample selection.

## Run without the dataset

Run from the extracted directory with Python 3.12. The supplied weights generate fresh results offline. The verifier checks archived predictions, annotations summarized as proposal overlaps, selected IDs and model replay. The HTML sampler uses the same fitted bases.

```sh
python -m pip install -r requirements.txt
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c SHA256SUMS
python round5/verify.py
python round5/generate.py output --method context --cluster 104 --seed 5109
python round5/generate.py output --method context --wide 2 --seed 9701
python round5/generate.py output --method context --wide 3 --seed 9702
python round5/report.py
```

## Refit

Work in a separate copy. Original JPEGs and raw mask files are omitted. The archive retains the exact per-proposal IoU vectors for naming and evaluation, generic candidate coordinates, source filenames and hashes. First download the photos, then recreate the arrays. Compare boxes against the archived versions before reusing IoUs. Library or compiler changes can affect numerical ties and proposal order. The evaluation script's default path uses original target masks if available. The supplied cached-IoU path verifies proposal geometry first.

```sh
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python sources.py round5/photos.json
python round5/shared.py
g++ -O3 -std=c++17 -shared -fPIC round5/context/votes.cpp -o round5/context/votes.so
python -m round5.context.run --fit --predict name cars bikes
python round5/graph/run.py
python round5/hierarchy/run.py
python round5/repeat/run.py
python round5/synthesize.py
python round5/evaluate.py --cached-iou
python round5/blind.py
python round5/wider.py
python round5/widecheck.py
python round5/audit.py
python round5/verify.py
python round5/report.py
# Optional chart with Node.js and @napi-rs/canvas
node round5/plot.cjs
```

The recorded reviews and captions concern the archived run. If refitting changes cluster identities or samples, repeat the review and update the captions.
