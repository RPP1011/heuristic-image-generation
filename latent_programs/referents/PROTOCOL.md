# What does the speaker mean?

The [size analysis](../seams/DIAGNOSIS.md) found that estimates for
small objects often include more of another object. Some speech also
uses a word as a modifier. This development study separates whether
a speaker names the topic of a scene, where it lies, and how to group
independent observations for generation.

## Evidence

Use only RGB, timed speech and pointing in the [frozen training split](../run/discovery/challenge.json).
Learn a shared estimate of how likely another narration record of the
same photo is to use the same term. Fit on original terms from multiply
narrated training photos. Use only generic neighboring function words,
punctuation, timing, position, repetition and the earlier event score.
Use no term identity, category label, annotation mask or generated image
to learn this rule. A repeated mention can refer to a color too.
Records need not be from distinct people.

For each word estimate the spread of the gesture in independent scenes
and how the local appearance under the cursor differs from its surroundings.
Take the scale and appearance statistics from other photos only when
estimating a training observation. Allow only the eight lesson photos to
contribute to that lesson. No adjustment of shared weights on new terms.
Use nearby speech about other objects as competing spatial evidence.
Keep the [previous boundary method](../seams/PROTOCOL.md) as control.

## Fresh photo comparison

Use every aligned event from train shard 10. Keep its IDs disjoint from
earlier fits, lessons and evaluation shards. Use the previous one-event
priority and exact-word evaluation. Freeze predictions including the
language scores before accessing any polygons. Keep unmatched queries
in the presence analysis. They can include missing annotations or labels
whose names differ. For the rate of a verified match, use only words
with the exact name in the evaluation category list. Measure, within
words, the probability that a score ranks a matched photo above an
unmatched photo. Use ties worth half and average over words with both
outcomes. Compare the shared rule to earlier priority. This measures
association with the evaluation inventory. It cannot certify a word's
grammatical role or visual recognizability.

Test the previous graph, a scale change alone, the adjusted graph without
competing gestures, without appearance recurrence, with another term's
prior, and the full method. On eligible matched photos score overlap,
precision, recall, centroid hit, boundary F1, overlap below .10, the
fraction where another category overlaps the estimate more and log
base two area ratio as [before](../seams/DIAGNOSIS.md). Require a
positive lower paired limit for improvement over the previous method
in overall overlap and a reduction in wrong-category rate on small
subjects to claim progress on both. Report all three size bands. Require
positive lower limits in overlap against the individual omissions to
attribute gains to the respective cues. Use the full fit regardless.

## Generation

1. Preserve all 475 ordered triples and reflections from the boundary
   experiment. Change support only. Realign with the original registration.
2. Keep the new support. Let the repeat-mention prediction and agreement
   with recurring appearance and scale influence which observations form
   a group. Use a larger pool of up to 64 training observations per term.
   Learn from no more than the eight authorized photos per new term.
   Keep three independent positive contributors per mode. This joint
   comparison cannot attribute changes to any one ranking or pool size.
3. Use the earlier single renderer. Preserve all 520 outputs per condition
   and all 32 attempts per condition at the paper descriptions. Keep
   all 256 original programs unchanged after lessons. Report normalized
   shape changes, source resemblance, linked edits and complete galleries.
   Retain direct 8-bit color as an editable option. No reader, exemplar
   retrieval at inference or supplied subject slots.

Use 4,000 bootstrap draws at seed 734721, averaging within photos, words
or unordered pairs first. Preserve all prior studies. Keep the
[DreamLite2 quality requirement](../quality/PROTOCOL.md) before any
human annotation. Numerical checks cannot pass it.
