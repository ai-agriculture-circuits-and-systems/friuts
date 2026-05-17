#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 fruits 数据集（分类目录）标准化为 PV 风格结构，并生成 per-image CSV/JSON 与 COCO 合并标注。

输入（当前目录下）：
  fruits/fruits/fruits/<class>/*.jpg

输出：
  fruits/
    fruits/<class>/color/{images,csv,json,sets}/
    fruits/labelmap.json
    annotations/combined_instances_{train,val,test}.json
    annotations/combined_color_instances_{train,val,test}.json
    data/origin/raw_class_folders/<original_tree>

规则：
- 因为没有 bbox 标注，本脚本为每张图生成整图 bbox：[0,0,w,h]
- 自动按每类 70%/15%/15% 随机划分 train/val/test（固定 seed）
- 图片重命名为：{uuid}___{原始文件名}
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import uuid
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]  # fruits/
# 原始目录在该仓库里可能有 2~3 层 fruits/fruits/...，这里做一次自动探测
RAW_CANDIDATES = [
    ROOT / "fruits" / "fruits" / "fruits",
    ROOT / "fruits" / "fruits",
    ROOT / "fruits",
]
RAW = next((p for p in RAW_CANDIDATES if p.is_dir() and any(d.is_dir() for d in p.iterdir())), RAW_CANDIDATES[0])
ORIGIN = ROOT / "data" / "origin" / "raw_class_folders"
ANN_DIR = ROOT / "annotations"
MAIN = ROOT / "fruits"
VARIANT = "color"

SPLITS = ["train", "val", "test"]
SEED = 42

LICENSE = {
    "name": "Creative Commons Attribution 4.0 International",
    "url": "https://creativecommons.org/licenses/by/4.0/",
}


def ensure_dirs(classes: list[str]):
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    MAIN.mkdir(parents=True, exist_ok=True)
    for cls in classes:
        base = MAIN / cls / VARIANT
        for d in ("images", "csv", "json", "sets"):
            (base / d).mkdir(parents=True, exist_ok=True)


def write_labelmap(classes: list[str]):
    lm = [{"object_id": 0, "label_id": 0, "keyboard_shortcut": "0", "object_name": "background"}]
    for i, name in enumerate(classes, start=1):
        lm.append({"object_id": i, "label_id": i, "keyboard_shortcut": str(i), "object_name": name})
    (MAIN / "labelmap.json").write_text(json.dumps(lm, ensure_ascii=False, indent=2), encoding="utf-8")


def big_cat_id(label_id: int) -> int:
    return 2000000000 + int(label_id)


def main():
    if not RAW.is_dir():
        raise FileNotFoundError(f"找不到原始分类目录: {RAW}")

    classes = sorted([d.name for d in RAW.iterdir() if d.is_dir() and not d.name.startswith(".")])
    ensure_dirs(classes)
    write_labelmap(classes)

    # 归档原始目录树（保留副本）
    ORIGIN.mkdir(parents=True, exist_ok=True)
    if RAW.exists():
        dst = ORIGIN / "fruits"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(RAW, dst)

    random.seed(SEED)

    per_class_files = {c: {s: [] for s in SPLITS} for c in classes}
    coco = {s: {"info": {"description": "fruits (standardized)", "version": "1.0"}, "images": [], "annotations": [], "categories": []} for s in SPLITS}
    categories = [{"id": big_cat_id(i), "name": classes[i - 1], "supercategory": "fruit"} for i in range(1, len(classes) + 1)]
    for s in SPLITS:
        coco[s]["categories"] = categories

    img_id = 1000000000
    ann_id = 3000000000

    for cls in classes:
        imgs = sorted([p for p in (RAW / cls).iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        random.shuffle(imgs)
        n = len(imgs)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        train_imgs = imgs[:n_train]
        val_imgs = imgs[n_train:n_train + n_val]
        test_imgs = imgs[n_train + n_val:]

        split_map = {"train": train_imgs, "val": val_imgs, "test": test_imgs}

        for split, items in split_map.items():
            for src_img in items:
                try:
                    with Image.open(src_img) as im:
                        w, h = im.size
                except Exception:
                    continue

                u = str(uuid.uuid4())
                new_name = f"{u}___{src_img.name}"
                new_stem = Path(new_name).stem

                label_id = classes.index(cls) + 1
                cat_id = big_cat_id(label_id)

                dst_img = MAIN / cls / VARIANT / "images" / new_name
                shutil.copy2(src_img, dst_img)

                # per-image CSV
                csv_path = MAIN / cls / VARIANT / "csv" / f"{new_stem}.csv"
                with open(csv_path, "w", encoding="utf-8", newline="") as f:
                    wr = csv.writer(f)
                    wr.writerow(["#item", "x", "y", "width", "height", "label"])
                    item_id = int(u.replace("-", "")[:10], 16) % 10_000_000_000
                    wr.writerow([item_id, 0, 0, w, h, label_id])

                # per-image JSON
                image_id = img_id
                img_id += 1
                ann_id += 1
                payload = {
                    "info": {
                        "description": "data",
                        "version": "1.0",
                        "year": 2025,
                        "contributor": "standardization",
                        "source": "fruits_zip",
                        "license": LICENSE,
                    },
                    "images": [
                        {
                            "id": image_id,
                            "width": w,
                            "height": h,
                            "file_name": new_name,
                            "size": dst_img.stat().st_size,
                            "format": "JPG" if dst_img.suffix.lower() in (".jpg", ".jpeg") else "PNG",
                            "url": "",
                            "hash": "",
                            "status": "success",
                            "original_filename": src_img.name,
                        }
                    ],
                    "annotations": [
                        {
                            "id": ann_id,
                            "image_id": image_id,
                            "category_id": cat_id,
                            "segmentation": [],
                            "area": float(w * h),
                            "bbox": [0, 0, float(w), float(h)],
                            "iscrowd": 0,
                        }
                    ],
                    "categories": [
                        {"id": cat_id, "name": cls, "supercategory": "fruit"}
                    ],
                }
                (MAIN / cls / VARIANT / "json" / f"{new_stem}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

                # sets list stores filename (with extension) like PV doc
                per_class_files[cls][split].append(new_name)

                # COCO
                coco[split]["images"].append({"id": image_id, "width": w, "height": h, "file_name": new_name})
                coco[split]["annotations"].append({"id": ann_id, "image_id": image_id, "category_id": cat_id, "bbox": [0, 0, w, h], "area": float(w * h), "iscrowd": 0})

    # sets
    for cls in classes:
        sets_dir = MAIN / cls / VARIANT / "sets"
        all_files = []
        for split in SPLITS:
            files = list(dict.fromkeys(per_class_files[cls][split]))
            (sets_dir / f"{split}.txt").write_text("\n".join(files) + ("\n" if files else ""), encoding="utf-8")
            all_files.extend(files)
        (sets_dir / "all.txt").write_text("\n".join(list(dict.fromkeys(all_files))) + ("\n" if all_files else ""), encoding="utf-8")

    # combined coco
    for split in SPLITS:
        payload = coco[split]
        (ANN_DIR / f"combined_instances_{split}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        (ANN_DIR / f"combined_color_instances_{split}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Done. Standardized under:", MAIN)


if __name__ == "__main__":
    main()

