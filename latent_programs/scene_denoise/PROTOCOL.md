# Does iterative denoising help fill an absent stroke?

This is an exploratory diagnostic on the frozen [sketch split](../partfirst/COMPLETION.md).
Use all 52 evaluation words and their 48 gallery sketches, with the same exclusions,
masks and visible-only transforms as the earlier task. The noun is supplied. Only
the missing stroke is variable. The observed strokes are locked.

Compare the same retrieval bank of visible-context proposals in five ways.
Use the most similar proposal, a one-step weighted average, a one-step proposal
maximizing expected geometric agreement, a direct weighted draw, and an
eight-step denoiser. Log weights are the existing visible-context scores divided
by 0.06. Equal arc-length samples define 48 editable points per stroke.
Align drawing direction to the top proposal. The iterative method starts from
Gaussian noise around the conditional mean. For independent Gaussian corruption
of coordinates at each scale, calculate the exact posterior mean over the
proposal paths and make a deterministic reverse step. Use eight geometrically
spaced noise levels from 1024 down to 8 scene units then emit the clean estimate.
Average eight seeds, never select by target performance. The direct draw is a
control for sampling a mode without iteration. No training on evaluation images.

The primary endpoint is the paired difference in symmetric curve proximity between
iterative and top proposal, averaging within noun first. Also report single-pass
baselines and the range of per-noun differences. Use 10,000 paired bootstrap draws
over words with seed 81723. This checks refinement under a proposal prior using
sketch inputs. It does not measure text planning, photographic quality or new
subject acquisition. It uses a retrieval index, separate from the production bank.

## Outcome

The eight-step prediction scored 0.2132 versus 0.2422 for the single top
proposal. The mean paired difference was −0.0290 with a 95% interval from
−0.0383 to −0.0196. Nine of 52 nouns improved. A one-pass choice maximizing
expected proximity to other proposals scored 0.2584. The iterative sampler
differed by only +0.0021 from a direct draw, with a 95% interval from
−0.0013 to +0.0056. This experiment favors a stronger decision rule under
the same prior for single-answer reconstruction. It leaves learning a better
prior and sampling diverse completions open.

Run `OPENBLAS_NUM_THREADS=1 python3 -B -m scene_denoise.check` from
latent_programs with the original partfirst cache. The trial checks every
mask and single-pass retrieval score against run/partfirst/completion.json.
See run/scene_denoise for per-drawing scores and aggregate results.
The archive omits the raw Quick, Draw! cache. Source drawings are available
from [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset)
under CC BY 4.0, with the original split and source IDs in run/partfirst/sources.json.
