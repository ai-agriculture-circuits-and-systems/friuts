# Fruits Object Detection Dataset (Standardized)

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](#changelog)

Standardized fruits dataset for **fruit category detection** (**multi-class bbox**).
It is converted into the same standardized PV layout used across this database (see `scripts/` and the generated `annotations/`).

- Original export: YOLO txt labels (class id in label files is always 0; category is extracted from file names)
- Task: detection (fruit categories)
- Modality: RGB
- Images: 400 total (train 272 / val 48 / test 80)
- Classes: 12
- Class names: apple, banana, grapes, guava, hogplum, hogpulm, jackfruit, lichi, litchi, mango, orange, papaya
- Annotations: per-image CSV + JSON; COCO format available (generated)
- License: CC BY 4.0 (see `LICENSE`)

## TL;DR
- Task: detection (fruit categories)
- Platform: ground (field/handheld)
- Real/Synthetic: real
- Annotations: pixel bboxes (COCO-style JSON + CSV)

## Dataset structure
```
Fruits Images Dataset_Object Detection/
├── strawberries/
│   ├── <fruit>/color/
│   │   ├── csv/
│   │   ├── json/
│   │   ├── images/
│   │   └── sets/
│   └── labelmap.json
├── annotations/
│   ├── combined_instances_train.json
│   ├── combined_instances_val.json
│   └── combined_instances_test.json
└── data/origin/
    └── raw_yolo/
```

## Annotation schema
- Per-image JSON is a COCO-style single-image file:
  - `images` : one image entry
  - `annotations`: one or more bbox annotations
  - `categories`: only the classes present in this image (single class for this dataset)
- CSV rows:
  - `#item,x,y,width,height,label`

## Download
- Local files live in this directory; see `data/origin/raw_yolo/` for the preserved original export.

## Quick start
Use `strawberries/<fruit>/color/` for training pipelines that expect this PV layout.

## License
See `LICENSE`.

## Citation
- If you use this dataset, please cite the original dataset source and the conversion workflow.

## Changelog
- Converted into PV layout + COCO merged annotations.
- Conversion year: 2025
- Contributor: standardization
