# Experiment archive

[Project goal and current evidence](README.md) · [Agent guide](AGENTS.md)

The studies below use different models and supervision. Each report describes its own inputs, tests and limitations.

## Acquiring and decoding new words

[Study 2](latent_programs/concepts/README.md) holds each word out of its own rule fit, then teaches it from contrasting locations on separate images. It tests 716 noun-like terms on COCO and 523 of them on Open Images. Word filters improved cell ranking across 80 categories, but the previous locator performed better at assigning two names to two subjects. Run `python3 -m concepts.inspect` from `latent_programs/` for the interactive report, including [visual decodes](latent_programs/run/concepts/decoded.png), decision traces and failure cases.

## Learning from narrated photos and video

[What does a word predict?](latent_programs/knowledge/README.md) tests 2,260 words using timed pointing, video and a separate multiview check. The fixed program scored 0.640 AUC across 80 categories, compared with 0.634 for simple word counts and 0.687 for the existing locator trained on more data. New-word acquisition remained inconclusive. The [protocol](latent_programs/knowledge/PROTOCOL.md) and [results](latent_programs/run/knowledge/) include failed edits and controls. Run `python3 -m knowledge.inspect_words` from `latent_programs/` to build the offline inspector.

## Early editors and visual programs

![Shoe edits with single PCA directions, 12 controls and 16 controls](shoe_disentanglement/edits.png)

The [visual program experiment](latent_programs/README.md) learns 256 reusable patterns from photos. Inspect the effect of one pattern, try a hand-written edit, or see how other cells vote to replace it. The [composition experiment](latent_programs/COMPOSITIONS.md) tests how well groups of four cells transfer across images. The text sampler produces coarse color and texture studies.

[Recursive rule discovery](latent_programs/GENERATORS.md) tests whether short programs can infer missing visual rules. The offline explorer traces each vote and compares the result with independent COCO photos.

[Vocabulary revision](latent_programs/EVOLUTION.md) follows a learned gradient through four scales and tests which changes improved reconstruction at a fixed storage budget.

[Training for prediction](latent_programs/PREDICTION.md) compares reconstruction alone with masked prediction, cross-scale prediction and both together.

[Decoder-only programming](latent_programs/OBJECTS.md) shows how to construct six objects by hand. The strictest test produces a sailboat using only pattern IDs.

[DreamLite2 comparison](latent_programs/benchmarks/README.md) tracks automatic generation and editing separately from the hand-programmed examples. The [supervised region model](latent_programs/regions/README.md) scored [0.58589 on GenEval](latent_programs/benchmarks/geneval/regions01/README.md) against a target of 0.75. It recombines quantized COCO training regions. [GenEval 2](latent_programs/benchmarks/geneval2/README.md) scored 39.64 AM and 6.81 GM. Six benchmarks remain unscored. The [expanded vocabulary](latent_programs/regions/EXPANDED.md) is a separate experiment.

The [action experiment](latent_programs/actions/README.md) learns when to place objects near wrists, knees or ankles. Its viewer holds the actor fixed during a verb edit. The [pose editor](latent_programs/articulation/README.md) adds direct joint control while preserving the same texture codes. An automatic kick still puts the ball near the knee in the example.

The [photo editor](latent_programs/photoedit/README.md) tests whether changing an object name redirects a color edit in a supplied photograph. Its paired trials include successful edits and failures.

The [framing and color study](latent_programs/clarity/README.md) compared 1,600 development renders on Runpod. A smaller subject size and local shading improved detection on fresh draws. The gallery also shows why detections can miss incorrect spatial relations. The scored model remains unchanged.

[Visual context discovery](latent_programs/scenery/README.md) found groups associated with snow, fields and surf without using words during clustering. Scrambling tile positions preserved almost all the caption signal. Inspect the signed tile contributions, mixed groups and editing failures in this separate development experiment.

[Learning spatial relationships](latent_programs/relations/README.md) tests a separate model with 94 object pairs withheld from relation fitting. It learns 24 geometric templates using human boxes, then predicts their mixture from text. The viewer compares 195 automatic layouts with their predecessors and allows direct edits to one relationship.

[Latent space and region editing](latent_programs/branches/README.md) separates decoder fidelity, region selection and edit stability on 1,942 held-out photos. Try a signed color edit on your own image, save its region tree and undo it. The optional second detail pattern improves reconstruction at a higher storage cost.

## Drawing on one grid

[Giraffe comparison](latent_programs/planning/GIRAFFE.md) shows how much shape information enters through the words and through a separate supervised control.

[One-grid generation](latent_programs/continuum/README.md) draws a full image without separate objects or backgrounds. It learns local color structure and still misses the requested subjects. The [layered comparison](latent_programs/fullscene/README.md) isolates how much recognizable shape and texture come from stored examples.

[Hierarchical planning and the split inspector](latent_programs/planning/README.md) trace a generated pixel from caption and layout through two color decisions and a texture code. Inspect how parent, neighboring patterns and words affect each choice. A fixed-layout test exposes a failure to bind attributes and relations to subjects.

## Motion, views and edit transfer

[Following one edit](latent_programs/motion/THREAD.md) compared trajectories on 16 new MOVi-E scenes. The more complex tracker failed to improve reliably over chaining.

[Motion and edit transfer](latent_programs/motion/README.md) tests which parts of a motion forecast need training. A fixed two-frame tracker beat the original forecast on 14 of 16 fresh clips. A two-byte motion code routed 56.7% of visible edits to the correct next cell.

[One byte of motion per point](latent_programs/motion/CROSSING.md) reduced RGB image error by 10.9% across 16 new MOVi-E scenes. The decoder replays compact scene files and exposes point velocities. Grouped edits still drift off target.

[When an edit goes out of view](latent_programs/motion/CLEARANCE.md) follows the same 64 points through a camera turn. More photo edits disappeared and returned correctly, but visible hits fell and moving blockers remain unresolved.

[Short camera tracks](latent_programs/motion/INTERVAL.md) improved geometry and local edits across 144 held-out photo views at fixed scene size. The [frame inspector](latent_programs/transfer_pose/VIDEO.md#inspect-one-frame) shows how the video demos reuse one surface.

[Moving samples or hiding them](latent_programs/motion/SHIELD.md) compares visibility rules and position corrections. On 15 new MOVi-E scenes, tracking reduced image error by 1.2% without adding codes. Sparse photo views yielded too few usable tracks.

[When should an edit disappear?](latent_programs/motion/RETURN.md) Adding two bytes of surface direction and testing depth improved successful hide-and-return edits from 7 to 59 of 181 on eight new subjects. Most failures still involve a visible tint on a hidden surface.

[Following a click through video](latent_programs/motion/ORBIT.md) uses short tracks to place a tint in new images. On 12 new uCO3D subjects this reduced error from 19.25 to 13.28 pixels. The visibility audit shows why even an accurate position can yield a missing edit.

[Locating a photo edit across views](latent_programs/motion/ANCHOR.md) tests 48 clicks on eight new uCO3D scenes. Simulating a second matching pixel cut tint error from 10.37 to 3.52 pixels. Automatic patch matching failed to reproduce the gain.

[Programmable 3D views](latent_programs/motion/TRANSFER.md) reuse one set of quantized points to render four new camera angles. A JSON command can recolor, translate or rotate a selected group across views. The held-out evaluation measures where color edits actually land.

## Shape, pose and part experiments

[20-byte shape programs](latent_programs/assembly/README.md) generate stills without an input image and test edits on unseen objects. Learned regions beat a fixed grid but trailed a linear code. [Checking for detached parts](latent_programs/assembly/CONTACT.md) reduced fragmentation in generated images. [Adaptive height cuts](latent_programs/assembly/REPLICATION.md) improved edit overlap on fresh identities.

[Repair gaps in generated meshes](latent_programs/assembly/DISTANCE.md) compares two ways to turn the same shape program into editable surfaces. A tighter cutoff and local connections raised the number of single-body meshes from 54 to 95 of 128. Newly learned weights gave slightly better visible edits.

[Decode a 3D mesh](latent_programs/assembly/MESH.md) from 20 bytes plus shared weights. The [table GLB](latent_programs/assembly/table.glb) has five editable parts. [Group edits across views](latent_programs/assembly/EXPAND.md) tests a five-bit selection on 128 new objects.

[One shape in four places](latent_programs/assembly/LOCAL.md) shows how to rotate one support of a table while leaving the other three untouched. Preserving part boundaries in 20 bytes improves held-out silhouettes and visible edits over PCA. Recovering the same part from another observation remains difficult.

[Inspect the 3D dictionary](latent_programs/assembly/BUDGET.md) traces four individual weight choices to four corners of a table. [Rotation transfer](latent_programs/assembly/ROTATION.md) tests finding an edited part on new depth observations. [Dividing the same 20 bytes](latent_programs/assembly/MEMORY.md) between drawing and recognition raises identity matching from 24 to 103 of 128.

[Still image generation](latent_programs/stills/README.md) isolates renderer errors with the latent codes held fixed. The offline studio exports images and editable programs for 18 calibrated subjects.

[Editing learned part hierarchies](latent_programs/transfer_pose/README.md) uses three or four bytes to pose each calibrated robot. Three RGB views selected by camera direction retained 67.3% change-region IoU compared with 67.4% using all six. The offline editor lets you inspect each command and its forecast. The [video command](latent_programs/transfer_pose/VIDEO.md) renders a sequence of joint values to MP4.

[Learning parts from simultaneous motion](latent_programs/passive/README.md) tests whether longer tracks yield more editable groups. The [revised renderer](latent_programs/motion/FRONT.md) reduces unintended recoloring on the isolated movement test.

[Nested motion controls](latent_programs/tree/README.md) combine independently measured movements in withheld poses. An offline viewer exposes the inferred hierarchy. A single extra depth image resolved two ambiguous orders in a follow-up.

[Moving part discovery](latent_programs/joints/README.md) turns calibrated depth observations into a movable point set and a 12-byte command. The comparison includes 2, 4, 8 and 12 views per position, a failure on a utility knife and an offline 3D inspector.

## Size of the region models

| Implementation | Files on disk | Unpacked numerical arrays | Example regions |
|---|---:|---:|---:|
| Scored region generator or development photo editor | 3.01 MB | 6.72 MB | 640 |
| Pose editor | 3.87 MB | 8.18 MB | 783 |
| Expanded vocabulary | 22.21 MB | 55.64 MB | 5,427 |

Each row includes the base files once. The two extensions are separate. The shared pattern dictionary contains 256 patterns with 16 float32 values each, or 16 KiB of numerical data. Most of the base model consists of compressed example grids and masks. There are 957,456 grid cells, including padding. A neural parameter count would omit this memory.

The [exact byte inventory](latent_programs/run/model_size.json) includes file hashes. MB denotes 1,000,000 bytes. File sizes count the dictionary, indices, fitted rules where applicable and private appearance banks. Array sizes exclude JSON, Python object overhead, temporary images and working memory. Neither column includes executable code, training data, dependencies or external judges. To reproduce these figures after materializing all three banks, run `python model_size.py` in `latent_programs/`.

## Run the interactive demos

Run the following from the repository root with Python 3.12. Open the generated HTML files in a browser. Each page embeds its own weights and runs offline. Building the demos requires no GPU or source dataset.

```sh
python -m pip install numpy pillow
python build_demos.py
```

| Experiment | Generated page | Included materials |
|---|---|---|
| [Fashion-MNIST](atelier/README.md) | `atelier/fashion_lab.html` | 28 × 28 grayscale sampler, training loop and model selection |
| [Color shoes](shoe_generator/README.md) | `shoe_generator/shoe_lab.html` | 64 × 64 generator, accepted checkpoints and inspectable patch refinements |
| [Feature controls](shoe_disentanglement/README.md) | `shoe_disentanglement/shoe_controls.html` | Interactive solver, C++ renderer, calibration and evaluation code, raw measurements |
| [Visual programs](latent_programs/README.md) | `latent_programs/inspector.html` | 128 × 128 codec, dictionary, attention map and four-dataset training run |
| [Visual rules](latent_programs/GENERATORS.md) | `latent_programs/rule_explorer.html` | Explore 4,096 generated rules, compare hidden cases and export JSON |
| [Vocabulary revision](latent_programs/EVOLUTION.md) | `latent_programs/evolution.html` | Trace 1,024 patterns and inspect three correction updates |
| [Learning to predict](latent_programs/PREDICTION.md) | `latent_programs/prediction.html` | Compare matched patterns, replay masks and recover fine detail |
| [Objects from scratch](latent_programs/OBJECTS.md) | `latent_programs/objects.html` | Inspect hand-written programs, combine edits and export codes |

Each experiment has its own working directory. Follow its README for training, evaluation and test dependencies.

## Independence of the shoe controls

The solver estimates each shoe's local response to changes in its PCA coordinates. It adjusts the coordinates until the measured properties approach the requested values. The solver keeps the style and random texture draws fixed.

On the same 3,168 single-feature requests, the 12-control solver with a second correction passed 94.2% when judged on its 12 targets. Checking four more properties reduced that figure to 17.9%. Explicitly optimizing all 16 brought it to 68.6% on those same requests. When all 16 properties were themselves tested as edit targets, 60.4% of 4,224 attempts passed. Success requires every measured change to be within 0.15 within-style standard deviations of its goal for a requested step of ±0.60.

![Mean changes in measured properties](shoe_disentanglement/feature_response.png)

These are measurements on generated images. Visually meaningful changes can still escape the measured properties. See the [protocol and limitations](shoe_disentanglement/README.md) for details.

## Data and use

The repository contains learned parameters, generated examples and measurements. Original dataset photos are excluded. The shoe experiments use [UT Zappos50K](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) by Aron Yu and Kristen Grauman for academic, non-commercial research. The clothing experiment uses [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Han Xiao, Kashif Rasul and Roland Vollgraf.

## Image classification

[ImageNet-1K without neural networks](imagenet/README.md) includes the training and inference code, fitted statistical models, and reproducible validation comparisons.
