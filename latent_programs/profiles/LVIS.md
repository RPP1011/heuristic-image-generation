# Supplementary coverage on LVIS

The [COCO evaluation](../run/profiles/scores.json) had no official
categories for any of the 16 lesson terms. Keep all parameters, test
methods and predictions from [the original freeze](https://github.com/RPP1011/Heuristic-Learning/commit/37e5f84)
unchanged. Test the same probabilities on LVIS v1 validation.
The forecasts were committed before acquiring LVIS. The primary
outcome remains the COCO result. No model or threshold changes.

Use the official category name and supplied synonym list. Lowercase
and convert underscores to spaces. Match whole strings exactly,
without hand additions, stemming, substrings or category unions.
Exclude a category matching more than one of our terms. Include all
unambiguous matches. Require disjoint photo IDs from the original
training and lesson photos and all shards in the primary test split
check. Use the numeric COCO identifier from the supplied image URL.
Report missing categories, matching categories and masks actually
scored. Skip crowd and invalid polygons. Use the same coordinate
normalization, scoring, dictionary order, within-photo means, term
means, paired intervals and separate coverage of lesson terms.

This is a supplementary test of typical shape only. LVIS uses photos
from the COCO collection. The independent unit for uncertainty is
the term. No new annotations, added photo-level supervision, model
updates, output selection or claim of blind naming.
