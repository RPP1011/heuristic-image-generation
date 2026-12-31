# Can repeated features change the material at the right site?

The [initial test](../../run/distinctive/attribution.json) saw no reliable
gain in the share of the named object through selecting entire observations.
Try local attribution at fixed geometry. Use exactly the 475 new triples,
all earlier flips, original contexts per pose index, registration, coverage,
quantization, region links, language and seeds. No further tuning after
reading the transfer or source results. This remains a development test.

For each contributor sample the same descriptors on a 12 × 12 lattice.
Exclude all three contributing photos from the reference bank. Score each
site by how much better it matches independent photos with the same word
than the reference population. Use the original gesture-derived regions
and their fitted material weights as a starting point. Favor foreground
locations and use the spatially varying word evidence to reweight the
three inputs before quantization. Require three positive contributions.
Use a common color and detail rule for the two new generators.

Generate all 520 prompts from the distinctive grouping, the new material
with foreground evidence alone and the new material with local word
evidence. Preserve every output. Hold geometry, sampling and backgrounds
fixed. Test manual changes and switching material at edited coordinates.
Keep the same reference, retention, reversal, edit and resemblance checks
as [the main experiment](../PROTOCOL.md).

Use the [same assignment audit](../../provenance/PROTOCOL.md) on the
379 original poses, considering the spatially varying mixture before
contrast adjustment and quantization. Compare the original regional
weights, the foreground adjustment alone, the word scores displaced by
half a frame, the same word's mean score per view broadcast everywhere,
and the full local evidence. Reuse the earlier location hashes. Archive
hashes of the exact per-site weights and both fitted models before joining
the evaluation labels. For an improvement require paired 95% intervals
above zero for extra material on target and below zero for material on
other objects against **all** controls on the full set of poses. Also
report the fixed draws. Use the same word bootstrap. This cannot test
whether a viewer will recognize the outputs.
