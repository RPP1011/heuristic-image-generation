# Reference-free program sampling

This separate diagnostic tests assembly without a target silhouette. Use the same 2,048 training programs and learned region bank. Draw 128 codes for each rule from seed 1079. Compare three policies.

- Draw a whole training program at random. Measure how well the quantized library itself represents common shapes.
- Sample each slot independently from its training histogram.
- Sample slots in a random order. At each slot, count each training example with weight exp(−1.25 × number of disagreements on assigned slots). Sample a value from this weighted histogram. Update disagreement counts. The first draw has no conditioning. Record the probabilities for inspection.

Report the fraction of outputs with no exact training match, the number of slots changed from the nearest training code and exact matches in decoded fields as a safeguard against duplicate options. For each output compare its projections against all 128 test identities. Average silhouette IoU over the same three oblique views, then take the nearest reference. Repeat in the opposite direction to check reference coverage. Use these as descriptive comparisons only. Proximity to a small set favors common shapes and cannot prove realism or semantic novelty. Neither test images nor labels enter sampling. Display the first eight runs in fixed order with no quality selection. Compare all methods, including failures.

## Results

| Policy | Unseen codes / 128 | Unseen fields / 128 | Distinct codes | Median changed slots | Output → test IoU | Test → output IoU |
|---|---:|---:|---:|---:|---:|---:|
| Training record | 0 | 0 | 115 | 0 | .696 | .651 |
| Independent | 128 | 128 | 128 | 12.5 | .562 | .483 |
| Conditional | 126 | 126 | 127 | 5 | .602 | .581 |

[All draws](../run/assembly_samples.json) include the 20-byte hex code. Each decision records the slot, sampled option, probability and minimum disagreements to a single training code so far. The record policy logs the training row. All policies use the same fields and renderer. No training point clouds are required to draw or replay.

The conditional policy moves toward common shapes while reducing the number of changed slots. The first conditional draw repeats an entire training program. The second changes five slots and leaves a floating fragment. These results do not isolate the benefit of context from simply copying more of one shape. A stronger control should match the distance to the nearest training program.

![First eight draws in fixed order, each shown twice](samples.png)
