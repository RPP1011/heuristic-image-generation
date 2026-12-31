# Can a newly learned color word change the intended material?

The current grammar cannot express a simple attribute on either
subject. Extend it to allow one modifier on each subject independently.
Preserve the [earlier pose bank](../distinctive/README.md), spatial
planner, context, seed choices and one shared decoder even if the new
edge rule helps. Material is a separate experiment. Give each subject
its own editable color and retain all vertex and region edits. Carry out
all color changes in the actual program before rasterization.

## What is supplied

The 11 spoken terms are black, blue, brown, green, grey, orange, pink,
purple, red, white and yellow. Treat gray as a spelling of grey. Accept
a modifier before a known noun. A solitary “orange” keeps its original
noun meaning. Do not give the system RGB values, hue ranges or an
adjective-specific rule. The sampling grid, color space, smoothing,
reference contrast, grammar and material transformation are programmed.
Discovering the existence of adjectives is outside this test.

## Evidence

Use the original 6,060 training photographs with narration, RGB and
pointing and the existing frozen timing profile. Store quantized color
observations under each word. Contrast the indicated color histogram
with the same gesture translated half a frame and with the distribution
under other color words. Derive a swatch by pooling evidence across
independent photographs. Use at most one observation per term per photo.
No training on evaluation RGB, category labels, new lesson photos or
reference illustrations. Keep the entire index and rejected cases.

Test on all three [disjoint development panels](../reach/README.md).
Use the existing photo sets of 2,048, 2,083 and 2,066 pictures. For
every pair of different color terms with distinct timed events, compare
the sum of the two correctly assigned scores against exchanging the
names. Compare against a cyclic exchange of reference names in the order
above and independently displacing the query pointers by half a frame.
Use the indicated RGB at both locations, without an object crop or
category mask. Give ties half credit, report exclusions, average within
photos, and use 4,000 paired bootstrap resamples of photos at seed
734721. Require positive 95% lower limits over chance and both controls
on each panel. Record per-word performance and all misses. The task
supplies two possible words. It cannot establish free naming or an
understanding of material identity.

## Frozen generation

When applying an adjective to a noun, withhold **all** references whose
narration contains the exact noun token, in any order or utterance.
Do this separately per subject and record the reference counts. This
exclusion tests recombination of words. The represented object may
still be present in an uncaptioned form. A program changes only the RGB
of selected foreground cells. Include an all-cell alternative and
the unchanged program in the editor. No image matching, human selection,
reference retrieval or new shared fit at generation.

Use the first of the four [challenge seeds](../run/discovery/challenge.json)
for each of the 80 terms in original order. For index i assign colors
i and i+5 modulo 11. Generate both prompts separately. For every row
of the existing 100 pair reversals use its original seed. Index the 100
distinct seeds by first appearance and use colors i and i+5 modulo 11.
Render both adjective assignments in both directions. Keep all 560 new
images. Also check all 520 unmodified prompts against the previous
archive. Retain the same 32 reference attempts without simplification.
Verify that each reversal changes only parent coordinates, geometry and
region links remain unchanged, and editing one subject preserves the
entire sibling and background programs. Check pixel localization on all
160 single-subject changes of adjective relative to the original image.
Report the size of the change, unchanged examples, color separation,
full images, all eight-shot draws and failures. Do not use similarity
to our own swatch as proof of word learning or recognition.
Use the [minimum visual standard](../quality/PROTOCOL.md) throughout.

## Empty reference case found before evaluation

The initial palette build failed a positive-count assertion. Only
one of the 880 combinations has zero observations after exclusion.
“Orange orange” (trial c076) removes every reference to its modifier,
since the two tokens coincide. Keep the exclusion rule, emit the
uncolored baseline as an explicitly marked failed attempt in the
archive and assign no credit. Do not replace it, use a supplied shade
or borrow the unfiltered color. Report the number of distinct programs
that actually change and warn the user for any such ungrounded request.
This clarification preceded the first assignment scores and renders.
