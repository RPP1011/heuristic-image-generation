# Are the two objects always drawn at about the same scale?

The [background comparison](../backdrops/README.md) left subjects
floating even when the space behind them became more varied. Before
changing the planner, measure what its pair sizing rule does to relative
scale. This is a post hoc development diagnostic. It uses the previous
[matched mentions](../run/referents/matches.json) only for evaluation.
No fitting, prompt edits or image selection.

For every original term and each of the four existing seeds, draw the
paired subject program with occurrence zero as in the current generator.
Calculate projected high-opacity area before clipping or mutual occlusion.
This is the number of cells of opacity at least 16/31 times 16 times the
determinant of the parent scale transform. Normalize by canvas area.
Check that this gives the same values as planning both nouns together.
Inspect the 100 reversal units separately using their original seeds.

Compare to the earlier held-out photos from shard 10. Include every
photo with two or more distinct exact matches to original terms in
the evaluation archive. Form all unordered pairs within each photo.
Area is the archived count of positive sites in a 32 × 32 evaluation
mask for that word divided by 1,024. Multiple instances of the same
word are grouped, and small or partially visible objects can be
underestimated. Use a half-site floor in both domains.

Measure smaller and larger area fractions, absolute log2 area ratio,
fraction of pairs differing by at least 4×, and agreement in which
term is larger with ties worth one half. Use all four seeds on the
same two terms. Average within each photo before taking 4,000 paired
bootstrap draws over photos with seed 734721. Report all denominators,
including the overlap with the 100 challenge pairs. Retain all rows.
A narrower range in programs would diagnose a potential framing
problem. A wider range alone cannot establish realism or prompt fidelity.
This analysis must never supply a per-word or global size to the planner.
