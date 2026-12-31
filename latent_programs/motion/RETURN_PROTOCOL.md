# Surface visibility confirmation plan

Frozen before the first evaluation on the eight return videos. These are the next eight smallest remaining videos after the 36 previous subjects, with disjoint sequence IDs and file digests. Staging checks include calibration and arc availability. The previous twelve orbit subjects are now development data. We screened appearance matching, orientation estimates, depth evidence, their combinations and thresholds there, with the aim of retaining about 90% of visible clicks. No new weights are fitted.

Use up to 36 source clicks per subject with no future-view eligibility filter. Evaluate all in-frame projections into 02, 05, 08 and 11. For return events, take the first consecutive hidden then visible pair per click, with both in frame. Use the segmented reference only to issue clicks and evaluate. The algorithm receives the click coordinates and the existing calibrated RGB observations.

Compare combined to the existing always-on edit on identical addresses. Require at least 85% visible gate recall, at least 80% of the baseline visible hit rate, at least a 20 percentage point reduction in strong hidden changes, and positive lower 95% paired bootstrap bounds on both balanced performance and return success. Average rates across subjects with eligible examples, resample subjects in pairs 10,000 times with seed 412. A hit requires RGB absolute channel sum of at least 8 within 8 pixels, quiet requires less than 8 everywhere, strong means at least 32. Balanced performance averages hit on visible and quiet on hidden.

Prefer the extra orientation machinery only with positive lower paired bounds on within-subject visibility AUROC gains over each of source angle, depth and simple_depth, and no loss in mean balanced performance against those controls. Report the joint direction alone and other ablations even if the comparisons fail. These are pilot diagnostic gates without correction for multiple comparisons. No scaling on this evidence alone.

## Frozen files

    b48f90c52f2a740a208a291d90d1bc4c9677566e05e7283713d7efa5d073f4b7  motion/return_eval.py
    e5d13b8b7f0b4b1193653815aa77d28f4573063750a6ba668ca089e341bce0e7  motion/return_data.py
    2742b0f8634d1550cebf40462eb45a5286985da282c52225a4501e03115ccc30  motion/sightline.py
    27bd270c2477ff0e73515de163bd4990169bd46ff194117a4098cd6590f93d58  motion/facing.py
    593c86acb82b5cc84260a80e97a4d65ebb693db28fe43f3509a69338e0e1811c  motion/blockers.py
