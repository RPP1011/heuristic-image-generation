# COCO 2017 instance mask provenance

Use the [official COCO download](https://cocodataset.org/#download), [2017 train/validation annotations archive](https://images.cocodataset.org/annotations/annotations_trainval2017.zip). The full HTTPS download was verified from the development workspace. ZIP size is 252,907,541 bytes and SHA-256 is `113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268`. Open only `annotations/instances_train2017.json` for fitting. Validation annotations share the archive and must stay out of fitting.

## Joining the photographs

The training JSON has 118,287 image records and 860,001 annotations on 117,266 distinct image IDs. Match the [pinned COCO Parquet files](../shards.txt) from [detection-datasets/coco](https://huggingface.co/datasets/detection-datasets/coco/tree/cf0b22332314a937e9dc8a1957b21725430bb41d) by numeric `image_id` to `images[].id` and `annotations[].image_id`. The annotation's own `id` identifies a single instance. Check original dimensions before transforming masks, record unmatched IDs, and keep all instances of one photograph in the same split.

The [COCO format](https://cocodataset.org/#format-data) gives one or more polygons for a noncrowd instance. Union its polygons in source coordinates. The 10,052 crowd records use run-length encoding. Use [COCO's annToMask](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/coco.py) or explicitly exclude crowds. Apply the same crop and spatial transform to each mask and its photo. These masks provide human supervision even if category names are never used.

## Credit and release

Instance annotations © COCO Consortium, COCO 2017 Dataset v1.0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain this credit, the source and license links, and describe changes such as mask rasterization, cropping and resizing. The [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) treat photographs separately under [Flickr terms](https://www.flickr.com/creativecommons/). Annotation permission does not extend to the photographs, extracted RGB cutouts or an entire checkpoint by default.

For checkpoint provenance retain the archive hash, Parquet revision, image and annotation IDs, split and transform parameters. Each image record includes `file_name`, `width`, `height`, `date_captured`, `flickr_url`, `coco_url` and a license ID linked to `licenses[].name` and `licenses[].url`. The JSON lacks creator names. Verify photographer credit and individual terms at the source before redistributing identifiable examples or crops. Keep raw images and per-example pixel assets outside Git.

## Region atlas 01

The [fitted index](../run/region_atlas.json) retains the per-image source metadata and license table. Of 628 source photos, 624 carry ID 4 (CC BY 2.0) and four carry ID 7 (no known copyright restrictions). Only those two IDs occurred among selected examples. The official S3 archive mirror passed the checksum above. The 40 Parquet joins left zero selected IDs unmatched. The [procedure](README.md) describes transformation of the training annotations and photos. The 4 × 4 pattern dictionary predates this experiment and retains its original training provenance.
