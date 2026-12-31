# Which subject was covered?

This is a descriptive analysis specified after seeing the overlap
results, the persistent computer in the mouse scene and other wrong
objects. Use only the frozen predictions on shard 9, never the
generator's training sources. Keep exactly the same mask eligibility
rules. Compare intersection over union for the named object with
the best overlap for a different annotated category in the same
photo. Use zero if none. A tie does not count as a different winner.

Report this rate, the fraction with target overlap below .10 and the
predicted to target area ratio (in log base two) in three bins of
ground-truth union area. Use less than 1/16 of the frame, 1/16 through
less than 1/4, and at least 1/4. Limit predicted area below to one
grid cell for logs. Average within photo first. Compare the prior
motion condition and the graph with the same bootstrap as before.

This is not a naming score. One label can cover many instances, and
some mentioned objects have no eligible annotation. The highest
competing overlap depends on scene complexity. Size and vocabulary
can covary. No test measurement enters the generator.
