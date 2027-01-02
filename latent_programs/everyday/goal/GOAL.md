# Goal: subject coverage comparable to a diffusion model

**A person can describe an everyday scene and every subject in it is built, not dropped or swapped.**

## Measure

Coverage is the share of described pairs, such as "man on surfboard", where the system can build both nouns. Pairs come from the COCO caption memory in `docs/prompt-memory.json`: 85,460 mentions across 1,064 nouns, after removing words that are not things. Run `coverage.py`. A noun counts only when the phrase "a <noun>" becomes a scene in the real system.

Counting pairs matters. A prompt fails if either subject is missing, so covering 12% of mentions today covers only 0.9% of pairs.

## Targets

| Stage | Nouns added | Target | Builds | Reviewed by a person |
|---|---|---|---|---|
| Start | 0 | | 0.9% | |
| 1. Everyday core | 50 | 43% | 45.0% | not done |
| 2. Most scenes | 200 | 84% | 84.3% | not done |
| 3. COCO breadth | 500 | 96% | 96.0% | not done |
| 4. Open vocabulary | set after measuring | 90% of prompts on an open prompt set | 18% on DiffusionDB | not done |

657 nouns were added in total, which gives 97.5% of pairs. The stage 2 and 3 rows are the best 200 and best 500 of those (`best200.txt`, `best500.txt`, `milestones.py`).

What the 681 working nouns are: 428 with their own drawing, 124 places, 114 other names for one of those, and 15 category words drawn as one example ("vehicle" as a car). Without the category words, coverage is 97.2%.

**Whole phrases: 94.8%.** This stricter measure (`phrase_rate.py`) needs the verb and preposition to work too. The rest are declined with a reason, not drawn wrong on purpose.

## Known faults

- No person has reviewed the drawings, so no noun meets the "done" rule below yet.
- Some words have the wrong sense in context. "Turkey in a pan" is a live turkey.
- "Over" places things in the air. A horse over a barrier hovers in a standing pose, it does not jump.
- A sign on a wall still has its post. Boats and docks can overlap.
- Nothing can be put inside a car, building or oven yet, and these are declined.
- Counts such as "two dogs" are still declined.
- "Pin" is read as "pen", "kit" as "kite" and "suite" as "suit", because that is how the captions use them.

### Stage 4 baseline, measured 2 January 2027

Share of texts where every physical thing named is one the system can build (`prompts_cov.py`, `growth.py`). Things are found with WordNet and hand lists, so treat these as good to a few points.

| Text | Every thing builds | Single mentions |
|---|---|---|
| COCO val2017 captions, 25,014 | 73% | 89% |
| PartiPrompts, 1,632 | 42% | 62% |
| DiffusionDB, 20,000 unique prompts | 18% | 45% |

**Sentences as written parse far less often:** 4.4% of COCO captions, 8.1% of PartiPrompts first clauses, 1.0% of DiffusionDB first clauses (3,000, 1,632 and 3,000 tried). Run `parse_rate.py`. The parser takes short phrases and rejects words like "is", "of", "two" and "sits". This is now the main limit, ahead of vocabulary.

The 96% in stage 3 counts pairs of frequent nouns from the caption memory. It is not the share of real captions that work.

More nouns on DiffusionDB, chosen on half the prompts and scored on the other half: +100 gives 36%, +500 gives 56%, +1,000 gives 68%, +4,000 gives 87%. `backlog_diffusiondb.json` has the order.

COCO captions contain almost no fantasy, art, history or brands, so 96% here must not be reported as parity with diffusion models.

## Build templates, not nouns

`backlog.json` orders nouns by how many pairs each one completes. Build the template first, then fill in its nouns.

1. **Settings**: ground, horizon, sky and backdrop. Street, field, beach, water, room, grass, snow. These are the largest gap.
2. **People**: one jointed body, with age, clothing, hair and pose. Man, woman, boy, surfer and skier are settings of it.
3. **Four-legged animals**: one jointed body. Dog, cat, horse, cow, sheep, elephant, zebra, giraffe and bear.
4. **Objects**: the existing part primitives.
5. **Synonyms**: one lesson each. Bike, sofa, television.
6. **Plants, food and piles**: repeated or scattered parts. Tree, grass, salad, broccoli.

Actions come with people. "Man riding a wave" needs a pose and contact, and a noun list does not supply either.

## A noun is done when

- "a <noun>" parses and builds, and existing size, color and relation words work on it with no code for specific pairs.
- It uses a shared template or the shared primitives.
- The consistency tests pass.
- A person names it correctly from the picture without seeing the label.
- Where real 3D examples exist, its nearest held-out shapes are the right class.

Report the count that builds and the count that passed review separately.

## Rules

- No pretrained models, including for grading.
- No LLM when a prompt is being turned into a scene. LLM-written shapes are fine beforehand.
- An unknown noun is reported. A broader stand-in, such as "dog" for "affenpinscher", is shown as a stand-in and counted separately.

## Out of scope for this goal

Named people and characters, readable text, art styles and photographic realism. Diffusion models cover these, and vocabulary alone does not.
