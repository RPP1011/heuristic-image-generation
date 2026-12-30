# Offline heuristic scene model

This compact research release uses the detail-fusion variant, with 480 group templates learned from COCO 2017 train and a shared vocabulary of 3,837 texture patterns. It runs on CPU. Inference needs no photo bank, neural models or network after installation. This model is visibly less detailed than the separate photo blend generator.

From the extracted folder, use Python 3.10 or 3.11 with the supplied dependencies.

```sh
python -m pip install -r requirements.txt
python scene.py "A yellow bicycle and a purple umbrella" --seed 334 --out pair.png
python scene.py "Three apples on a teal background" --seed 336 --out fruit.png
python scene.py "A dog chasing a red frisbee through a field of tall wildflowers at dusk" --seed 340 --out dog.png
python test_scenes.py
```

Every run writes the 1024 × 1024 PNG and the interpreted program as a neighboring JSON file. Pick a fresh output name to keep an earlier render. The output resolution is higher than the 64 × 64 templates. The local texture operation works up to 256 × 256. Fine structures such as faces can collapse.

Try one to four objects, colors, a background color, and left of, right of, above or below for two objects. The model recognizes the 80 categories listed at the top of phrases.json. With a longer caption it will try to retain familiar objects and show its partial interpretation. Motion, verbs, complex spatial relationships, lighting instructions and style requests generally disappear. Use --strict to reject unsupported grammar.

This package includes only the fused weights. Other experimental modes, data preparation, attribution for the comparison photos, and evaluations are in the [research repository](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/text-scenes/scenes). Benchmark scores for the photo blend do not belong to this smaller model.

Data derived from [COCO 2017](https://cocodataset.org/), Lin et al., Microsoft COCO, Common Objects in Context. The compact model was fitted from aggregated descriptors of photographs marked CC BY 2.0 or CC BY-SA 2.0 in the training metadata, plus phrase counts over annotated COCO captions. The original images belong to their creators. No raw images are included. The original COCO annotation IDs and photo URLs for the fitted data are in credits.json. Template and texture adaptations distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
