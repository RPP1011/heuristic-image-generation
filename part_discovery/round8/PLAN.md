# Whole-frame capacity and sampling

Sample the first 2,304 items after shuffling the official COCO unlabeled2017 manifest with Python random seed 8081, independent of category, image content and aspect ratio. First 2,048 train. Last 256 evaluation. No earlier project images, part annotations, car alignment, reference objects, condition labels or per-category branches. Resize complete images directly to 128 by 128 RGB, preserving borders at the cost of aspect ratio. Reserve evaluation images for metrics and the first examples in manifest order.

Test fixed continuous coordinate budgets of 6, 64, 256, 1,024, 4,096 and 16,384. Compare a shared recursive local PCA with a full-frame orthonormal cosine transform and a fixed six-principal-component whole-image baseline. Use training energy to order coordinates globally, with no per-image index charge. Also compare selecting a variable subset per image and charging a 16-bit index per value against an equally sized dense code. Report reconstruction and unconditional generation separately.

For generation fit a shared distribution for the residual at each node given its coarser parent state. Compare with independent coefficients. Test on real held-out parents as well as by drawing whole images from scratch. Keep failures and unselected draws visible. The goal is to tell whether generalization extends beyond preserving information.
