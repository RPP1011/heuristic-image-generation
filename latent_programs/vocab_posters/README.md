# Poster subjects

[All 32 subjects](../run/vocab_posters/subjects.png) come from the seven existing browser settings at seed 2. They are supplied examples. No image recognition, geometry learning or new drawing code is involved here.

Run from `latent_programs` with Node 24. The Python sheet also uses NumPy, Pillow, SciPy and OpenCV.

```sh
node vocab_posters/build.mjs > /tmp/poster-subjects.json
node vocab_posters/check.test.mjs
python3 -B -m vocab_posters.proof
```

The exporter emits 32 subject records containing 1,148 surfaces and 123 name variants in 317,470 bytes of plain JSON including the trailing newline. Each source records the exact prompt, group and seed. Each scene is a subtree under an identity world. Supply a canvas before calling the ordinary renderer. The proof adds a neutral background and uses transformed outlines to center each subject independently.

The lighthouse retains its lantern. The train retains its attached carriages, locomotive and steam. The bouquet carries its flower heads. The tropical fish carries its own binding to the existing stripe material. Some original construction groups contain several subjects or nearby scenery. The exporter uses guarded, depth-ordered selections for those groups and drops attached scenery such as water reflections. It changes the name and pivot of detached environmental fragments with identity transforms. A renderer that changes any drawing order needs reinspection of those selections.

The browser tests validate references and compare independently rendered foregrounds with the same geometry in the original posters. All 71,750 pixels covered by identical subject surfaces on all four subpixel samples agreed at 256 square. This tests fidelity of the extraction. The sun is a disk, the cloud a thin slash, and the gull a distant silhouette. Their names do not establish reliable recognition or coverage of other views.
