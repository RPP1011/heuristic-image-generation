# Where do the weights lose the subject?

Inspect the parameters that actually drive grouping and generation.
This follow-up uses existing development data. Do not change the
published models. Keep evaluation labels out of the decoder and use
the same word bootstrap as the [primary study](PROTOCOL.md).

1. Reconstruct the 96-dimensional word filters from the shared precision
   matrix and the shrunk per-word moments. Work out which coefficients
   matter on actual inputs. Use all three development panels. Compare the
   real response against the generic one, the exchanged word and just
   the residual after subtracting the generic component. Zero each
   of the orientation, contrast and relative light groups separately.
   Also remove the off-diagonal terms of the precision matrix. Compare
   activations and whether a point scores higher on the named object
   than on a different labeled object, with ties worth half. Preserve
   missing and ineligible counts. This analysis concerns the filter
   before pointing and the boundary algorithm. The eight-example
   words have no matching evaluation masks and get no recognition score.
2. Replay all 475 poses in each version from the same three RGB
   observations as the published fit. Require byte-identical fitted
   foreground parameters. Measure how often the 64 × 8 × 64 learned
   neighbor table changes the chosen motif. Quantify loss from the
   original fused signal through the stored pose and the final codec.
   Disable neighbor voting, remove the motif gains or flatten cell
   colors at fixed opacity. Use the 192-square canonical surface,
   scoring sites with at least half opacity. Run the same quantizer
   and readout at every comparison. Measure disagreement with the
   continuous fused signal and signed gradient agreement. Separate
   color and structure from the outline. Track the influence of each
   source on the estimates, including wrong or unknown regions
   separately wherever the previous audit supplies them.
3. On all 320 single-subject prompts in the regrouped fit, leave the
   background, scale, position and random stream fixed. Intervene
   on the weight arrays before forming the scene program. Remove
   gains, zero dispersion, permute the within-subject RGB triples,
   flatten them, and disable the shared neighbor table. Keep pose
   order, region IDs and opacity constant. Show the first six in
   frozen order. Compare absolute changes within the actual projected
   subject and verify no change beyond affected decoder blocks.
   Include a neutral silhouette and readout bypass as diagnostics.

The purpose is to separate wrong source support, incompatible views,
a weak spatial representation, and damage from discrete coding.
A change in output pixels or an improved reconstruction of a bad
mixture cannot establish recognition. Do not choose outputs or promote
an ablation on this evidence.
