# Transferring six prompt and scene pairs

Use the six numbered JSON pairs in the first DreamLite2 run. Keep seed 2024. Verify their scenes against the archived JSON. Keep the other eight captions out of fitting, in original paper order. The pool was already visible, so this is a withheld fitting split, not a blind challenge.

Keep the four existing scene builders, browser generator, renderer and codebook fixed. Learn associations from the six training prompts, controls and named groups. Probe the original parser on training words and deletions only. Compile control ablations automatically from the frozen builders. Do not draw new subjects or add word lists for individual scenes. No image, caption from the test set or target-specific synonym enters fitting.

Compare the published browser planner, the six-example Python parser, and a portable planner with the fitted controls and the browser as fallback. Report any fallback separately. Learn an optional material transfer from the browser's existing palette responses on supported training nouns. Use the repository's WordNet noun data for lexical matching to the recorded groups. Keep the version with no material transfer as a control. Use the same seed for every run. Preserve errors and unsupported details.

Freeze the code and model digests before evaluation. Keep the first result for every prompt. Report successful program execution separately from a visual assessment of the requested subject, style, count and attributes. Check the saved scenes against the unchanged generators, token grids and decoder. No success threshold based on executable plans.
