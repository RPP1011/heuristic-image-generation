# Everyday vocabulary: short phrases to editable scenes

Turns a short phrase such as "a cat sitting on a chair" into named parts in centimetres, then into the scene program that `tabby/program.py` draws. There is no LLM and no trained model between the phrase and the scene.

![Selected phrases](scenes.jpg)

These 27 phrases were picked, not sampled at random.

## Run it

```sh
git clone https://github.com/RPP1011/cawl-inferior    # next to this repo, or set CAWL to its src folder
cd heuristic-image-generation/latent_programs/everyday
python3 -c "import world,cv2; cv2.imwrite('out.png', world.image('a cat sitting on a chair',512)[...,::-1])"
python3 test_world.py          # consistency checks
python3 goal/phrase_rate.py    # how many caption phrases build
python3 review.py animals      # contact sheets, in ../cache/everyday
```

It needs NumPy, OpenCV (`opencv-python-headless`) and the packages `tabby` uses. The real-prompt scores also need pandas and pyarrow. The shape grader in `fit/` also needs h5py and the ShapeNetPart files in `../cache/everyday/shapenetpart`. It was tested with cawl-inferior at `0448422` and `a9d2ab9`.

## Where things stand

| Measure | Result |
|---|---|
| Described noun pairs where both nouns build | 97.5% |
| Whole caption phrases that build, with verb and preposition | 94.8% |
| Real COCO captions where every named thing can be built | 73% |
| Real COCO captions that parse as written | 4.4% |
| DiffusionDB prompts where every named thing can be built | 18% |
| DiffusionDB first clauses that parse as written | 1.0% |

"Builds" means a scene comes out. No person has checked the drawings yet, and some are wrong. [goal/GOAL.md](goal/GOAL.md) has the targets, the known faults and how each number is measured. The parser is the main limit.

## What is learned and what is supplied

- **Written by an LLM ahead of time:** the object shapes, places, body templates and synonyms. This departs from the rule in `AGENTS.md` against hand-authored object geometry. It shows what the scene format can hold and how phrases map to it. It is not evidence of discovered concepts.
- **Learned from short lessons:** which operation each word performs, using Cawl's rewrite learner. `world.py` replaces that learner's vote so it handles more than two competing rules.
- **Fitted to data:** the size ranges of ten nouns, from ShapeNetPart (`fit/entries.json`).

Cost grows with each noun and each word. No rule names a pair of nouns.

## Files

| File | Job |
|---|---|
| `world.py` | Words, grammar, placement, phrase to scene |
| `stage.py` | Camera, depth order, backgrounds, shadows |
| `stock.py`, `things.py`, `furniture.py`, `sweep.py` | Objects and shared shape patterns |
| `beings.py` | People, four-legged animals and birds, with poses |
| `settings.py` | Places |
| `where.py` | Paths |
| `goal/` | Coverage scores and backlogs |
| `fit/` | Fitting size ranges and grading shapes against held-out ones |
