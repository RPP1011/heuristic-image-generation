# Learning how two subjects share the frame

The [gesture experiment](../framing/README.md) improved the predicted
order of subject areas, yet the objects still floated side by side at
nearly the same scale. Test a distribution over relative area, spacing,
offset and position learned from photos where the speaker points to
different objects. Change only the two parent positions and sizes.
All part coordinates, colors, bindings, orientations and background
cells must survive. Keep one editable decoder, including for a hand
written scene. No rendering, reader or hand-authored noun selects a draw.

## Training evidence

Use the existing 6,060 original training photos and the frozen 64
terms. Use only RGB, speech, pointing and [previous estimates](../referents/PROTOCOL.md)
learned from those inputs. Use the existing word and timing rules.
For each eligible co-mention measure both the spread of the cursor
and the extent of the inferred region in the photo. Positions and
bounding dimensions come from inferred regions. Give each eligible
photo total mass one, split over distinct pairs with centers separated
by at least 1/12 frame along some axis. Preserve training counts and
moments. Verify the absence of all 100 challenge combinations.

Learn a shared scale per word from the log area differences within
these photos, with a ridge prior from the previous cursor radii.
Use the mean of log area from the inferred region and log area from
the cursor covariance ellipse. Learn a joint distribution of the
residual and the position variables pooled across identities within
each dominant axis. Use exchange symmetry between the two subjects.
Keep quantized aggregate parameters only. The spatial lexicon supplies
the axis and sign. Both orders of a reversal use the same latent draw.
Do not fit any shared quantity to lessons. Keep the earlier gesture
prior for a new word. No evaluation masks for training or inference.

## Controls and commitments

Use the same four conditions throughout.

1. The published [gesture size](../framing/generate.py) planner.
2. The new word sizes and mean layout, with no sampled residual.
3. A sample with the relationship between relative size and the
   remaining layout variables shuffled. Use the same marginal draws.
4. The coupled sample.

Use a seed-only rule with no rejection. Keep the same four fixed
seeds for prediction. Before opening labels freeze all four
conditions for all unordered pairs of original words in each of the
four directions. Score on the next unused shard, COCO training shard
12, disjoint by photo ID. Keep every photo with at least two matched
original terms under the [earlier exact match rules](../framing/DIAGNOSIS.md).
Only for evaluation, convert the observed centroid difference to
the dominant directional relation, breaking ties horizontally. Supply
only this relation and two words as a query into the already frozen
prediction table. Report the number of coincident centers. Exclude
these undefined directions. Average within photo. Report both the
whole sample and the subset of word pairs absent in layout training.

Score distributions with the energy score, mean Euclidean distance
to truth less half the mean distance between draws, including the
diagonal. Lower is better. Evaluate the signed log2 area ratio (CRPS)
and separately the four normalized centroid coordinates. Also report
the joint score on those four coordinates and the two square roots
of normalized areas. Use the same half-site area floor as before.
To claim distribution improvement over the previous planner require
positive paired lower limits on both ratio and centroid gains. For a
coupling gain require a positive lower limit on joint improvement over
the shuffled control. Report ordering, absolute ratio error, frequency
of fourfold area differences and geometry even if these criteria fail.
Use pointwise paired 95% intervals with 4,000 resamples and seed
734721 over photos or challenge pairs. Report paired differences
against every control. Do not change thresholds after seeing results.

## Image quality and editing

Preserve all three new 200-image pair sets, plus all 320 unchanged
singles by program and file identity. Keep all 32 reference attempts
per variant and the fixed comparison. Check all image hashes, new
placement, center containment, high-opacity overlap, reversal and the
invariants above. Publish the first six complete reversals at native
resolution, every pair and the four whole-image diagnostics. Inspect
the full galleries for contact, exaggerated sizes, collisions, lighting,
identity, materials and scene coherence. Keep the [DreamLite2
requirement](../quality/PROTOCOL.md) active. Human judgments wait for
comparable generation quality.
