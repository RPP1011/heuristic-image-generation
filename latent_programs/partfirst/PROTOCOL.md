# Find recurring parts before pooling geometry

The prior [ellipse study](../partstudy/README.md) fitted geometry after combining coarse foreground estimates. Here we test per-observation matching. Separate the cluttered [photograph study](photos/PROTOCOL.md) from two input conditions on simpler line drawings. No semantic part labels, hidden neural weights, noun-specific drawing rules or human ranking of candidates. Word groups come from the datasets. Discovery of names is out of scope.

## Sketch observations

Use the first 96 records of each of 64 categories in [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) simplified drawings, regardless of the original game’s recognition flag. Use the first 48 for fitting and the next 48 only for scoring. Fix the [source lists](../run/partfirst/sources.json) and record hashes. These are distinct drawing IDs, not verified distinct artists. Inspect and refine on the first 12 development nouns. Freeze all methods before generating the other 52. No fresh noun tuning or selection. Use the same fit observations for all sketch arms. All subject counts, support memberships, locations and orientations are inferred.

## Pixel-only arms

The learner sees one raster per drawing, with no pen order, timing, stroke boundaries or trace identity. Thin to a one-pixel skeleton. Trace connected paths between branch points and split at bends or long intervals. Describe sites by position and doubled tangent angle. Compare local neighborhoods across drawings using symmetric nearest oriented sites with possible reflection. Choose a central pose from within-word agreement and a weak length prior.

- **pixels** uses that drawing for graph connectivity. Find supporting curves in up to 18 other examples. Keep arcs supported by at least three independently matched drawings. Estimate locations by averaging aligned sites, smoothing the displacements around junctions. The central drawing still influences topology and placement. Compare directly with the unchanged central drawing.
- **consensus** uses the central drawing only to choose the pose and orientation of nine other examples. Discard it, jointly align sites by symmetric votes between the nine drawings, and recover a new graph from overlap of smooth distance fields on the matched curves. Require support from three different drawings along most of each retained arc. This is the primary test of acquiring shape without tracing the center.
- **unaligned** uses identical nine neighbors, reflections, bandwidth, voting and tracing with all correspondence updates disabled. This isolates the effect of matching before pooling.

The **strokes** arm receives additional information about the pen trajectories. Its independent method and settings are documented separately. Keep each method’s predictions for all words, including empty or failed ones. Render the programs with the shared JS renderer, four-unit line width. Test local edits by shifting component one right 12 units and measuring any changes outside the union of its old and new visible sample footprints.

## Checks

Use the [fixed sketch reader](SCORE.md) and report 64-way top-1 and top-5, including the primary fresh noun split. Compare with the mean of 48 ink rasters, the medoid (largest mean cosine to the other smoothed rasters), first example, each anchor itself, and uniform chance. A positive paired lower 95% bound over the unaligned control is required to credit alignment with helping the reader. A gain over retrieval needs a positive lower bound against the medoid. The reader can reward blurry or generic shapes. Report failures as well as measurable improvements.

Separately, present the 52 fresh consensus drawings in a single random permutation, unlabeled and numbered, to a fresh model context without the candidate list or code. Record one free noun guess per drawing before revealing the labels. Score strict matches after lowercasing, trimming surrounding spaces and treating hyphens as spaces. Keep alternate answers and exclusions out of this score. Where additional contexts are available apply the same procedure independently to the other methods. This diagnostic tests model naming, not human recognition. Never feed guesses back to generation.
