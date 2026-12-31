# Goal challenge, version 1

Freeze before scoring. No substitution of a proxy, collection of a small
positive subset, or changing acceptance thresholds. Development is allowed
on other inputs. A failed round remains recorded. Test data never train
the model. Blind judgments must come from humans with no exposure to
targets or feedback. All results are required.

## Language

[Challenge](../run/discovery/challenge.json) defines the original 64 words,
four seeds, exact 16 held words and eight source IDs for each lesson, 100
unseen noun pairs with 200 prompts and 50 per direction. Build from all
aligned speech in the earlier fit/revision IDs. All training sources with
any held term, listed single-word substitute or its simple s/es form are
excluded before fitting. Neither label lists nor masks determine geometry.
The generic temporal dictionary uses no narrated word labels. Never use
the earlier word modes for this test. Only the eight listed sources per
new word may update its entry. Hash preexisting weights before and after.
No refit. Pairs never occurred together as literal tokens anywhere in the
13,349 source captions, including excluded ones. A pair's inverse uses
the same seed. Generate a single image from the prompt and seed alone.
Neither semantic labels, input pictures, reader scores nor a fixed screen
position may guide sampling. Record the full set and never replace misses.

* Three distinct, independently blinded human respondents per image.
  Give no noun options. For a pair, ask for two names and their relative
  direction in the respondent's chosen order with no crop or coordinate.
  Score normalized lowercase ASCII words with punctuation and initial
  articles removed. Accept only exact strings, regular s/es plurals and
  the aliases frozen in the challenge. Accept reversed noun order only
  with the inverse relation. Empty or unclear answers are incorrect.
  Majority means at least two of three individually correct full responses.
  Missing assignments mean incomplete evidence. No scores for missing people.
* Require at least 128/256 correct and at least 40 base terms with two or
  more correct seeds. Require 140/200 correct pair images, 26/64 novel
  images and no more than five percentage points of absolute base loss.
  Identical before/after RGB images reuse the same blinded decisions.
  Bootstrap original or novel noun identities and unordered pairs together
  across seeds or directions (4,000 draws, seed 734721). Report all cases.
  CLIP cannot be a judge or select prompts, renderings or models.

## Hidden information

Use 64 shared signed motif types trained from earlier RGB tracks. For a
new set of questions, withhold the entire eight-neighbor ring and its peak
location. Sample 16 interior windows per photo uniformly without replacement
(seed 174). No word input. Training uses only challenge training sources.
Test on all 2,931 photos in COCO shard 39 and the first 400 previously
unused Open Images validation IDs by the frozen hash order in open-ids.txt.
Include all available IDs and report coverage. Primary comparator is local
luminance, chromaticity and contrast plus quantized gradient orientation
as in assemblies.relations. Also test reversing the signed offsets. Require
positive mean bits saved with lower paired 95% bootstrap bound above zero
for joint, type and offset over the matched gradient control on both domains.
Units are photos. Use 4,000 paired bootstrap draws with seed 734721.

## RGB tracking and held-view edits

Development may use old 24–25 clips. Keep fresh MOVi-E test shards 34–37
unseen for scoring until tracker and controls are locked. At frame 3, use
96 separated clicks from motion.thread_truth.probes per clip. Neither
stratum nor ID nor visibility passes to tracking. At 11, 17 and 23 score
every visible query with a definite intervening blocker since the click,
including consecutive visible measurements after return. Count Euclidean
error at most six pixels in the 128 × 128 frame. The recovery test permits
RGB at the return, without future images or any supplied occlusion cue.
Report the stricter hidden-frame forecast separately. Controls are the
original screen position and chained adjacent DIS displacement followed
by one-step constant velocity from the last two observations. Also report
chaining including current RGB. Average within clip then across clips.
Require at least 30 eligible clips, at least 60% recovery, and strictly
positive lower paired 95% bounds against stationary and constant velocity.
Report dynamic and static separately. Use 4,000 whole-clip resamples,
seed 734721. No ground truth access during inference.

The separate edit test withholds all of frames 11, 17 and 23. Allow
interpolation from other RGB frames. Choose 100 target/sibling edits by
stable hash of clip ID, frame and click index, cycling clips before repeats.
Eligibility requires both visible at the query, same physical instance,
at least 12 px apart initially and at query. Choose the nearest eligible
sibling in the initial view. No filtering on prediction, contrast or result.
Write a small color edit to one predicted part. Use the shared renderer
for both views. A success requires peak absolute RGB change summed over
channels at least 24 within six pixels on the original surface, center of
change within six pixels, and zero change within three pixels of the
sibling. Count clipped-away edits as misses. Require 80/100. Compare
exchanged bindings and stationary. Report paired clip uncertainty.
Manual geometry, type-wide edits and parent transforms are additional
decoder tests. They cannot establish visual discovery.
