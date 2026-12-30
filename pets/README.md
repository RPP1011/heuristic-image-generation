# Can shoe programs make a pet?

Open [pet_gallery.html](pet_gallery.html) offline. Select a portrait to compare the same shape and two sources, inspect their contributions and read the program. The gallery contains the first 12 cats, the first 12 dogs and the first 16 draws with species labels withheld. All are 64 × 64. The generator uses no neural networks.

![First four cats and dogs with a fixed program and pair of source photographs per column](pet_comparison.png)

The old shape operations are usable across domains. The old surface operation can put two different faces on the same head. Reserving one region for a single photograph often helps, and the second dog illustrates a failure. The original seam shows a clear white face, while the regional blend inherits the other donor's poor contrast.

## What transfers?

**Whole animals.** Feed ground-truth foreground masks to the unmodified [disk encoder](../shoe_grammar/encode.cpp). Compare reconstructions of the same 3,662 test masks using the [local contour operation](../surface/contour.py). Overlap is mean per-image intersection over union (IoU). This measures reconstruction given a mask. It does not test localization or segmentation of an RGB photo.

| Boundary method | All | Cats | Dogs |
|---|---:|---:|---:|
| Union of disks | 93.36% | 94.09% | 93.01% |
| Gaussian smoothing with shoe settings | 93.96% | 94.65% | 93.63% |
| Frozen shoe tree | 94.02% | 94.71% | 93.70% |
| Pet tree with validation threshold | 94.26% | 95.00% | 93.91% |

The frozen tree gains only 0.068 percentage points over smoothing. Retraining adds 0.237 points over the frozen tree (95% paired bootstrap interval 0.222 to 0.252 points). The raw disk representation does most of the work. [Measurements](transfer.json)

**Portrait generation.** Supply a head box and mask per training photo. Fit 16 silhouette clusters separately for cats and dogs. Sample 256 of each. Within a cluster, use three masks to define a target. Try to cover it by composing subprograms from 24 other photos, at most one per photo. Reuse the frozen shoe dictionary and shoe contour tree throughout. The sampler uses the discrete grammar, bypassing the later parameterized stroke and recoloring experiments.

Of 512 shapes, 510 used a multi-disk shoe rule. All 512 final masks were distinct and none exactly matched a training crop mask. Before contour refinement, greedy coverage achieved 88.03% IoU with the constructed targets versus 61.96% with as many random roots from the same pools. This checks the search procedure. It gives no guarantee that the shapes are plausible or that the rule dictionary improves over individual disks. [Sampling results](sampling.json) · [Example programs and sources](examples.json)

**Surface synthesis.** Pick two of the six nearest training silhouettes in the same species. Reuse both donors across the paired comparisons. In the new method, average normalized interior gradient magnitude over aligned training crops and smooth the result by species. For a given shape, allocate the highest-scoring 60% to source A and the rest to B, soften the boundary and shift both palettes toward each other. The 60% choice is manual. No eye, nose or part annotations enter the blend. The region can retain most of a real animal's face.

| Rendering on the same 512 shapes | Balanced species accuracy |
|---|---:|
| Solid fill | 70.31% |
| Original shoe warp and seam | 78.13% |
| Original seam without warp | 82.81% |
| Source A alone | 83.79% |
| Fixed central region | 85.74% |
| Learned detail region | 85.74% |

A ridge classifier on pooled brightness and gradients fitted to 684 separate real crops scored 78.62% in five-fold cross-validation on those crops. The two-species score tests whether the requested category is legible to that classifier. A higher score on generated images can reflect exaggerated features. It cannot establish realism, novelty or learned anatomy. The generated set has equal species counts. The detail method gained 7.62 points over the original pipeline (95% paired bootstrap interval 4.30 to 11.14), but its difference from the fixed center was 0.00 points (−1.76 to +1.76). The intervals resample outputs conditional on this training bank and judge. [Probe results](appearance.json)

## What if the sampler never sees species?

![First 16 pooled draws](pooled.png)

Pool both species and fit 32 clusters and one detail map. Keep the same mask and head-box supervision. Reveal species only after choosing donors and rendering 512 portraits. There were 117 cat pairs, 245 dog pairs and 150 mixed pairs. The first portrait combines a Persian cat with a Havanese dog.

Same-species agreement was **70.70%** versus **56.51%** on average across 5,000 permutations of species labels over the training bank, keeping donor reuse and class counts fixed. The middle 95% of the shuffled results spanned 51.56% to 61.33%. Shape carries some species information. Pose, cropping and photographer choices can also explain part of it. The sampler has no explicit concept of a species or facial part. [Permutation test and sources](pooled.json)

A useful next test is to drop the head boxes, learn alignments from whole masks and compare against these annotated crops. This would quantify how much the current result depends on being told where a face is.

## Reproduce

Run inside this directory with a C++17 compiler. The CPU run used Python 3.11. The downloads total about 811 MB. Local intermediate data are ignored by Git.

```sh
python -m pip install numpy==2.4.6 scipy==1.17.1 scikit-learn==1.9.1 pillow==13.0.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -O3 -std=c++17 -shared -fPIC ../shoe_grammar/encode.cpp -o encode.so
python fetch.py
python prepare_pets.py
python transfer.py
python sample.py
python appearance.py
python pooled.py
python build.py
```

The build checks that expanding all 24 saved programs and applying the original tree reproduces the displayed masks exactly. After building, or with the checked-in gallery, run `node check.cjs` for a minimal DOM test. To regenerate the comparison figure with Node and Sharp, run `npm install --no-save --package-lock=false sharp` and `node comparison.cjs`.

Of 7,349 listed IDs, 7,335 yielded nonempty foreground masks. The official test split supplies 3,662 whole masks. Hashing image IDs within trainval assigns 2,989 masks to training and 684 to validation. The 3,664 usable annotated portraits are from trainval only. Of these, 2,980 supply programs and appearance and 684 supply the independent classifier. The split separates image IDs and does not certify that photographed animals are distinct. The gallery contains derived composites, with some visible clipping and ghosting.

Data and annotations from [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman and C. V. Jawahar, *Cats and Dogs*, CVPR 2012. Original photographs © their respective owners. Adaptations include cropping, resizing, masking, geometric resampling, palette changes and recombination. Derived images are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
