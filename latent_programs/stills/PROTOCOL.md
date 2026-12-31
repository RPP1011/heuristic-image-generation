# Still image comparison

Freeze the renderer after development on the laptop and drawer. Compare on the eight remaining ArtGS household subjects using their earlier 12-view calibrated motion programs. These identities and query images have appeared in earlier studies. No parameter search on them for this experiment. Score the first four end test views on each. First-state color only, no pasted layers. The second position supplied depth for the original part fit. Test RGB, alpha and motion labels are for scoring only. All commands set the moving part to its full learned excursion. Require identical visibility masks across recolors.

Compare the earlier soft renderer and its depth-weighted successor with the new renderer. Also compare narrow and wide fixed coverage with the identical new color rule, and a variant which allows gaps to be bridged across different part and depth labels. Use identical points and fitted transforms. The primary metric is sum of absolute RGB channel errors across the whole frame divided by three times the size of the reference foreground. Background is 232. This penalizes both spill and missing surfaces without rewarding empty backgrounds. Also report reference foreground error, whole-frame SSIM, silhouette IoU, missing and excess pixels, moving-part recolor IoU and false recolors. Use the earlier reference surface projection for moving pixels. Average four views per identity, then identities equally. Resample the eight identities with replacement 10,000 times (seed 781).

Advance as an optional still renderer if primary error decreases by 5% or more vs both previous renderers and on at least 6/8 against each, mean silhouette IoU improves vs both and mean recolor IoU loses no more than .01 against either. For replacement require additionally a positive paired 95% lower bound on primary improvements against both plus improvement on both IoUs. Credit part-aware gating only if it improves both mean primary error and edit IoU against ungated. Keep negative results. No paid scale-up on these previously used subjects.

Frozen files

- surface.py 8690f63744e117fe2cd9f2fbaa51ba82e6e7bbc9e98713f24db567a2fff8fb8b
- eval.py 75b43a8bffddb6666a79a05788a7c077e61ab016278f8dc833ee8ebc4d0f3c29
