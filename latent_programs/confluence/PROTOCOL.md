# One scene code, no compositing

The layered rendering intervention in [tableau](../tableau/PROTOCOL.md)
is historical. Stop using that path. Also defer the proposed layer
rendering in [echoes](../echoes/PROTOCOL.md). Keep the existing hidden
photo forecasts and evaluate those separately. Do not use an old
decoder to form targets, to initialize a scene or to change output.

* Infer poses and the setting together. Replace the unrelated context
  at the old pose index with measurements from the very same three
  sources, orientations and inferred outlines as the current pose.
  Use no assessment data. Freeze these measurements before evaluation.
  Share the original 64 terms and add 16 with their original eight
  examples alone. No optimization of shared weights.
* Given the prompt and seed, sample one common environment and the
  subject modes from their joint distribution. Use a factor connecting
  each pose to the same environment, retaining the old geometric pose
  priors. Solve coupled spatial constraints on one field of local
  coefficients and coarse scene statistics. Only that single field
  determines the scene code. No per-subject images, draw order, masks
  for blending, alpha, compositing, neural model or finishing pass.
  Decode one integer grid with the existing codec once. It must also
  work with a handwritten grid without access to the planner.
* Retain explicit geometry, local bindings, adjective and reference
  control. Test order invariance on the same constraints, effect in both
  directions, position and color edits, and exact replay. Compare a
  model with independent draws to coupled draws. Preserve the first
  four detailed prompts and all 320 three-noun trials, including plain,
  detailed and first-color substitution. Report changes to siblings.
  Keep the original 520 tasks, paired seeds, 100 reversals and 32
  reference attempts. No visual selection. Inspect the entire suite
  under [the existing quality requirement](../quality/PROTOCOL.md).
* Does a setting convey useful information about a subject? On COCO
  shard 39 predict the hidden subject's mean RGB5 for all 80 words from
  just the outer four rows and columns. Compare the mean under the
  original pose prior, conditioning on the rim, and the same likelihoods
  with the pose associations rolled one place within noun. Also compare
  subtracting the global rim difference with a fixed 0.25 coefficient
  for ambient light transfer, including a prior-only control. The rim
  may contain subject pixels. Freeze predictions before joining any
  labels. Only the evaluator uses known category masks to score mean
  squared error at matched nouns with at least four central sites. Use
  equal weight per word after averaging pictures, and paired intervals
  over words with 4,000 draws and seed 734721. A predictive claim needs
  improvement over both the prior and the wrong association with positive
  lower bounds. This is a development test, separate from generation.

## Decision after the sealed rim test

Commit 55f029a preceded label access. Matched pose selection raised
color error, while the one-quarter ambient change alone reduced it.
Keep the common scene field and use independent prior pose and setting
draws with the light change by default. Compare with the full discrete
joint draw using the same light change. The continuous graph is coupled
in both. This is an exploratory decision after the color test. It makes
the reused COCO result unsuitable as fresh confirmation. A preliminary
three-object smoke test showed excess diffusion. Set the fine neighbor
edge to 0.14, scene edge to 0.32, observation to 18 and environmental
precision to 52 before the two suites. Use 32 iterations from constant
15.5 throughout. Check convergence against 64 steps.
