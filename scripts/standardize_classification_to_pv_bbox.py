#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把“分类数据集”标准化成 PV 风格检测数据格式（用于 bbox）。

会为每张图生成：
- per-image CSV：`<main>/<class>/color/csv/<stem>.csv`
- per-image JSON（COCO-style single-image）：`<main>/<class>/color/json/<stem>.json`
- COCO combined：`annotations/combined_instances_{train,val,test}.json`
- （兼容）`annotations/combined_color_instances_{train,val,test}.json`
- sets：`<main>/<class>/color/sets/{train,val,test,all}.txt`
- labelmap：`<main>/labelmap.json`

关键假设（整图 bbox）：
- 本脚本没有原始 bbox 标注，因此对每张图生成整图 bbox：[0,0,width,height]

支持两种输入模式：

1) classification_from_folders
   输入：
     root/<train_dir>/<class_dir>/*.jpg|png
     root/<test_dir>/<class_dir>/*.jpg|png
     可选：
     root/<val_dir>/<class_dir>/*.jpg|png

   输出：
     类别由 train/val/test 三者的 class_dir 并集决定
     若没有 val_dir，则从 train_dir 中按 val_ratio 切分 val/train（seed 固定）

2) multi_from_filename
   输入：
     root/<image_dir>/*.jpg|png|jpeg

   从文件名中解析多标签集合（token 方式，基于 '_' 分割但支持括号内不分割）。
   同一张图会被复制到每个 token 对应的 `<class>/color/images/` 目录。

注意：
- sets 文件每行写入“stem”（不含扩展名），与 `Plant_Village_Apple-数据集结构说明.md` 一致。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image


IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def norm_class_name(s: str) -> str:
    s = (s or "").strip().lower()
    # Keep alnum + underscore; collapse others into underscore.
    s = s.replace("(", "_").replace(")", "_")
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def is_image_file(p: Path) -> bool:
    return p.is_file() and p.suffix in IMG_EXTS


def iter_images_recursively(dir_path: Path) -> Iterable[Path]:
    for p in dir_path.rglob("*"):
        if is_image_file(p):
            yield p


def list_images_in_dir(dir_path: Path) -> list[Path]:
    return sorted([p for p in dir_path.iterdir() if is_image_file(p)])


def big_cat_id(label_id: int) -> int:
    return 2000000000 + int(label_id)


def ensure_dirs(main_dir: Path, classes: list[str], variant: str) -> None:
    (main_dir / "labelmap.json").parent.mkdir(parents=True, exist_ok=True)
    for cls in classes:
        base = main_dir / cls / variant
        for d in ("images", "csv", "json", "sets"):
            (base / d).mkdir(parents=True, exist_ok=True)


def write_labelmap(main_dir: Path, classes: list[str]) -> None:
    lm = [{"object_id": 0, "label_id": 0, "keyboard_shortcut": "0", "object_name": "background"}]
    for i, name in enumerate(classes, start=1):
        lm.append({"object_id": i, "label_id": i, "keyboard_shortcut": str(i), "object_name": name})
    (main_dir / "labelmap.json").write_text(json.dumps(lm, ensure_ascii=False, indent=2), encoding="utf-8")


def new_image_name(src_img: Path) -> tuple[str, str, str]:
    u = str(uuid.uuid4())
    new_name = f"{u}___{src_img.name}"
    new_stem = Path(new_name).stem
    # Keep extension-case as in original
    return u, new_name, new_stem


def item_id_from_uuid(u: str) -> int:
    # 10-digit-ish deterministic id from uuid
    return int(u.replace("-", "")[:10], 16) % 10_000_000_000


def ensure_empty_dir(p: Path) -> None:
    if p.exists():
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
    p.mkdir(parents=True, exist_ok=True)


def image_format_from_suffix(p: Path) -> str:
    # PV uses "JPG" for jpg/jpeg and "PNG" for png
    suf = p.suffix.lower()
    if suf in (".jpg", ".jpeg"):
        return "JPG"
    if suf == ".png":
        return "PNG"
    return "JPG"


@dataclass(frozen=True)
class LicenseInfo:
    name: str
    url: str = ""

    def as_coco_obj(self) -> dict:
        obj = {"name": self.name}
        if self.url:
            obj["url"] = self.url
        return obj


def write_per_image_csv(csv_path: Path, stem: str, width: int, height: int, label_id: int, u: str) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["#item", "x", "y", "width", "height", "label"])
        wr.writerow([item_id_from_uuid(u), 0, 0, int(width), int(height), int(label_id)])


def write_per_image_json(
    json_path: Path,
    *,
    image_id: int,
    w: int,
    h: int,
    file_name: str,
    size_bytes: int,
    fmt: str,
    src_original_filename: str,
    cat_id: int,
    cls_name: str,
    ann_id: int,
    label_license: LicenseInfo,
    year: int,
    contributor: str,
    source: str,
    annotation_area: float,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "info": {
            "description": "data",
            "version": "1.0",
            "year": year,
            "contributor": contributor,
            "source": source,
            "license": label_license.as_coco_obj(),
        },
        "images": [
            {
                "id": image_id,
                "width": w,
                "height": h,
                "file_name": file_name,
                "size": size_bytes,
                "format": fmt,
                "url": "",
                "hash": "",
                "status": "success",
                "original_filename": src_original_filename,
            }
        ],
        "annotations": [
            {
                "id": ann_id,
                "image_id": image_id,
                "category_id": cat_id,
                "segmentation": [],
                "area": float(annotation_area),
                "bbox": [0, 0, float(w), float(h)],
            }
        ],
        "categories": [{"id": cat_id, "name": cls_name, "supercategory": "fruit"}],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_coco_template(description: str, categories: list[dict], splits: list[str]) -> dict:
    coco = {}
    for s in splits:
        coco[s] = {"info": {"description": description, "version": "1.0"}, "images": [], "annotations": [], "categories": categories}
    return coco


def write_combined_coco(ann_dir: Path, coco_by_split: dict, split_name: str) -> None:
    ann_dir.mkdir(parents=True, exist_ok=True)
    for k in ("combined_instances", "combined_color_instances"):
        out = ann_dir / f"{k}_{split_name}.json"
        out.write_text(json.dumps(coco_by_split[split_name], ensure_ascii=False, indent=2), encoding="utf-8")


def classification_from_folders(
    *,
    root: Path,
    train_dir: str,
    val_dir: str | None,
    test_dir: str,
    val_ratio: float,
    seed: int,
    main_dir: Path,
    variant: str,
    assume_size: tuple[int, int] | None,
    license_info: LicenseInfo,
    source_tag: str,
    year: int,
    contributor: str,
    force: bool,
) -> None:
    splits = ["train", "val", "test"]
    # Collect class folders from all provided splits.
    class_dirs: set[str] = set()
    split_dirs: dict[str, Path] = {}
    for s, dname in [("train", train_dir), ("val", val_dir), ("test", test_dir)]:
        if not dname:
            continue
        p = root / dname
        split_dirs[s] = p
        if p.is_dir():
            for child in p.iterdir():
                if child.is_dir() and not child.name.startswith("."):
                    class_dirs.add(norm_class_name(child.name))
    classes = sorted([c for c in class_dirs if c])
    if not classes:
        raise RuntimeError(f"No classes found under {root} using dirs: {train_dir}, {val_dir}, {test_dir}")

    if force and main_dir.exists():
        ensure_empty_dir(main_dir)
    main_dir.mkdir(parents=True, exist_ok=True)

    # Fresh output annotation dir
    ann_dir = root / "annotations"
    if force and ann_dir.exists():
        shutil.rmtree(ann_dir)
    ann_dir.mkdir(parents=True, exist_ok=True)

    ensure_dirs(main_dir, classes, variant=variant)
    write_labelmap(main_dir, classes)

    # Prepare raw class -> original folder names mapping for file scanning.
    # We keep it simple: for each normalized class token, scan any folder whose normalized name matches.
    def scan_images(split_path: Path, class_token: str) -> list[Path]:
        imgs: list[Path] = []
        if not split_path.is_dir():
            return imgs
        for child in split_path.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            if norm_class_name(child.name) != class_token:
                continue
            # fruits-360 结构可能是：<split>/<class>/<variety>/<images...>
            # 因此这里必须递归扫描。
            imgs.extend(list(iter_images_recursively(child)))
        return sorted(imgs)

    # Build split image lists (token -> list per split)
    rng = random.Random(seed)
    per_class_split_imgs: dict[str, dict[str, list[Path]]] = {c: {"train": [], "val": [], "test": []} for c in classes}

    for cls in classes:
        train_imgs = scan_images(root / train_dir, cls)
        test_imgs = scan_images(root / test_dir, cls)
        if val_dir and (root / val_dir).is_dir():
            val_imgs = scan_images(root / val_dir, cls)
        else:
            # deterministic split from train_imgs
            rng.shuffle(train_imgs)
            n_val = int(round(len(train_imgs) * val_ratio))
            n_val = max(0, min(len(train_imgs), n_val))
            val_imgs = train_imgs[:n_val]
            train_imgs = train_imgs[n_val:]

        per_class_split_imgs[cls]["train"] = train_imgs
        per_class_split_imgs[cls]["val"] = val_imgs
        per_class_split_imgs[cls]["test"] = test_imgs

    # Build combined COCO
    categories = [{"id": big_cat_id(i), "name": classes[i - 1], "supercategory": "fruit"} for i in range(1, len(classes) + 1)]
    coco_by_split = build_coco_template(f"{root.name} (standardized)", categories, splits)

    # Counters
    image_id = 1000000000
    ann_id = 3000000000
    item_uuid_prefix = 7000000000  # not used directly; keep deterministic ids from uuid

    # sets: token -> split -> list of stems
    per_class_sets: dict[str, dict[str, list[str]]] = {c: {s: [] for s in splits} for c in classes}

    # Process
    for cls in classes:
        label_id = classes.index(cls) + 1
        cat_id = big_cat_id(label_id)

        for split in splits:
            for src_img in per_class_split_imgs[cls][split]:
                try:
                    if assume_size is None:
                        with Image.open(src_img) as im:
                            w, h = im.size
                    else:
                        w, h = assume_size
                except Exception:
                    continue

                u, new_name, new_stem = new_image_name(src_img)
                dst_img = main_dir / cls / variant / "images" / new_name
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                if not dst_img.exists():
                    shutil.copy2(src_img, dst_img)

                fmt = image_format_from_suffix(dst_img)
                size_bytes = dst_img.stat().st_size

                # CSV + per-image JSON
                csv_path = main_dir / cls / variant / "csv" / f"{new_stem}.csv"
                json_path = main_dir / cls / variant / "json" / f"{new_stem}.json"
                ann_area = float(w * h)

                write_per_image_csv(csv_path, new_stem, w, h, label_id, u)

                image_id_local = image_id
                ann_id_local = ann_id
                image_id += 1
                ann_id += 1

                write_per_image_json(
                    json_path,
                    image_id=image_id_local,
                    w=w,
                    h=h,
                    file_name=new_name,
                    size_bytes=size_bytes,
                    fmt=fmt,
                    src_original_filename=src_img.name,
                    cat_id=cat_id,
                    cls_name=cls,
                    ann_id=ann_id_local,
                    label_license=license_info,
                    year=year,
                    contributor=contributor,
                    source=source_tag,
                    annotation_area=ann_area,
                )

                per_class_sets[cls][split].append(new_stem)

                # COCO image & annotation
                coco_by_split[split]["images"].append({"id": image_id_local, "width": w, "height": h, "file_name": new_name})
                coco_by_split[split]["annotations"].append(
                    {"id": ann_id_local, "image_id": image_id_local, "category_id": cat_id, "bbox": [0, 0, w, h], "area": float(w * h), "iscrowd": 0}
                )

    # Write sets files
    for cls in classes:
        sets_dir = main_dir / cls / variant / "sets"
        all_stems: list[str] = []
        for split in splits:
            stems = per_class_sets[cls][split]
            # stable dedupe
            stems = list(dict.fromkeys(stems))
            (sets_dir / f"{split}.txt").write_text("\n".join(stems) + ("\n" if stems else ""), encoding="utf-8")
            all_stems.extend(stems)
        all_stems = list(dict.fromkeys(all_stems))
        (sets_dir / "all.txt").write_text("\n".join(all_stems) + ("\n" if all_stems else ""), encoding="utf-8")

    # Write combined coco
    for split in splits:
        write_combined_coco(ann_dir, coco_by_split, split)


def split_tokens_from_stem(stem: str) -> list[str]:
    # Split stem by '_' but ignore underscores inside parentheses.
    tokens: list[str] = []
    buf = []
    depth = 0
    for ch in stem:
        if ch == "(":
            depth += 1
            buf.append(ch)
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
            continue
        if ch == "_" and depth == 0:
            tok = "".join(buf).strip()
            if tok:
                tokens.append(tok)
            buf = []
            continue
        buf.append(ch)
    tok = "".join(buf).strip()
    if tok:
        tokens.append(tok)

    # Remove trailing numeric id token if last token is digits
    if tokens and re.fullmatch(r"\d+", tokens[-1]):
        tokens = tokens[:-1]

    # Normalize tokens
    out: list[str] = []
    for t in tokens:
        # Replace parentheses with underscores and remove them.
        t = t.replace("(", "_").replace(")", "")
        out.append(norm_class_name(t))
    out = [t for t in out if t]
    return out


def multi_from_filename(
    *,
    root: Path,
    image_dir: str,
    main_dir: Path,
    variant: str,
    seed: int,
    val_ratio: float,
    license_info: LicenseInfo,
    source_tag: str,
    year: int,
    contributor: str,
    force: bool,
) -> None:
    splits = ["train", "val", "test"]
    img_root = root / image_dir
    if not img_root.is_dir():
        raise FileNotFoundError(f"Image dir not found: {img_root}")

    if force and main_dir.exists():
        ensure_empty_dir(main_dir)
    main_dir.mkdir(parents=True, exist_ok=True)

    ann_dir = root / "annotations"
    if force and ann_dir.exists():
        shutil.rmtree(ann_dir)
    ann_dir.mkdir(parents=True, exist_ok=True)

    # List all images
    all_images = list_images_in_dir(img_root)
    if not all_images:
        raise RuntimeError(f"No images found under {img_root}")

    # Parse token sets
    image_tokens: dict[Path, list[str]] = {}
    class_set: set[str] = set()
    for p in all_images:
        stem = p.stem
        # remove trailing _<digits> if present in filename
        stem_base = re.sub(r"_\d+$", "", stem)
        tokens = split_tokens_from_stem(stem_base)
        # Fallback: if parsing yields empty, keep stem (normalized)
        if not tokens:
            tokens = [norm_class_name(stem_base)]
        tokens = list(dict.fromkeys(tokens))
        image_tokens[p] = tokens
        class_set.update(tokens)

    classes = sorted(class_set)
    if not classes:
        raise RuntimeError("No classes parsed for multi-from-filename.")

    ensure_dirs(main_dir, classes, variant=variant)
    write_labelmap(main_dir, classes)

    categories = [{"id": big_cat_id(i), "name": classes[i - 1], "supercategory": "fruit"} for i in range(1, len(classes) + 1)]
    coco_by_split = build_coco_template(f"{root.name} (standardized)", categories, splits)

    rng = random.Random(seed)
    rng.shuffle(all_images)
    n_val = int(round(len(all_images) * val_ratio))
    n_val = max(0, min(len(all_images), n_val))
    # keep a test split as remaining tail 15% approximately (like 70/15/15)
    n_train = len(all_images) - n_val
    # split test as remaining after train cut: test = last n_test where n_test approx val_ratio
    # To keep deterministic and simple: choose test = last int(round(len*val_ratio)) as well, and train = rest.
    n_test = int(round(len(all_images) * val_ratio))
    n_test = max(0, min(len(all_images), n_test))
    n_train = len(all_images) - n_val - n_test
    n_train = max(0, n_train)

    train_imgs = all_images[:n_train]
    val_imgs = all_images[n_train : n_train + n_val]
    test_imgs = all_images[n_train + n_val :]

    split_map = {"train": train_imgs, "val": val_imgs, "test": test_imgs}

    per_class_sets: dict[str, dict[str, list[str]]] = {c: {s: [] for s in splits} for c in classes}

    image_id = 1000000000
    ann_id = 3000000000

    for split, imgs in split_map.items():
        for src_img in imgs:
            tokens = image_tokens[src_img]
            # open image for sizes
            try:
                with Image.open(src_img) as im:
                    w, h = im.size
            except Exception:
                continue

            u, new_name, new_stem = new_image_name(src_img)

            image_id_local = image_id
            image_id += 1

            # Add image once to coco
            coco_by_split[split]["images"].append({"id": image_id_local, "width": w, "height": h, "file_name": new_name})

            # For each token create annotation + per-token files
            for cls in tokens:
                label_id = classes.index(cls) + 1
                cat_id = big_cat_id(label_id)

                dst_img = main_dir / cls / variant / "images" / new_name
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                if not dst_img.exists():
                    shutil.copy2(src_img, dst_img)
                fmt = image_format_from_suffix(dst_img)
                size_bytes = dst_img.stat().st_size

                # Each token gets its own per-image csv/json with its own ann_id
                ann_id_local = ann_id
                ann_id += 1
                ann_area = float(w * h)

                csv_path = main_dir / cls / variant / "csv" / f"{new_stem}.csv"
                json_path = main_dir / cls / variant / "json" / f"{new_stem}.json"
                write_per_image_csv(csv_path, new_stem, w, h, label_id, u)

                write_per_image_json(
                    json_path,
                    image_id=image_id_local,
                    w=w,
                    h=h,
                    file_name=new_name,
                    size_bytes=size_bytes,
                    fmt=fmt,
                    src_original_filename=src_img.name,
                    cat_id=cat_id,
                    cls_name=cls,
                    ann_id=ann_id_local,
                    label_license=license_info,
                    year=year,
                    contributor=contributor,
                    source=source_tag,
                    annotation_area=ann_area,
                )

                per_class_sets[cls][split].append(new_stem)

                coco_by_split[split]["annotations"].append(
                    {"id": ann_id_local, "image_id": image_id_local, "category_id": cat_id, "bbox": [0, 0, w, h], "area": float(w * h), "iscrowd": 0}
                )

    # Write sets files
    for cls in classes:
        sets_dir = main_dir / cls / variant / "sets"
        all_stems: list[str] = []
        for split in splits:
            stems = list(dict.fromkeys(per_class_sets[cls][split]))
            (sets_dir / f"{split}.txt").write_text("\n".join(stems) + ("\n" if stems else ""), encoding="utf-8")
            all_stems.extend(stems)
        all_stems = list(dict.fromkeys(all_stems))
        (sets_dir / "all.txt").write_text("\n".join(all_stems) + ("\n" if all_stems else ""), encoding="utf-8")

    # Write combined coco
    for split in splits:
        write_combined_coco(ann_dir, coco_by_split, split)


def fruitvision_from_nested_states(
    *,
    root: Path,
    main_dir: Path,
    variant: str,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    license_info: LicenseInfo,
    source_tag: str,
    year: int,
    contributor: str,
    force: bool,
) -> None:
    """
    FruitVision 目录结构（已解压并扁平化后）：
      root/<FruitType>/{Fresh,Rotten,Formalin-mixed}/images...
    """
    # Map folder names -> normalized class tokens
    states = {
        "Fresh": "fresh",
        "Rotten": "rotten",
        "Formalin-mixed": "formalin_mixed",
    }

    splits = ["train", "val", "test"]
    ann_dir = root / "annotations"

    if force and main_dir.exists():
        ensure_empty_dir(main_dir)
    main_dir.mkdir(parents=True, exist_ok=True)
    if force and ann_dir.exists():
        shutil.rmtree(ann_dir)
    ann_dir.mkdir(parents=True, exist_ok=True)

    class_imgs: dict[str, list[Path]] = {v: [] for v in states.values()}
    # Collect images from all fruit type directories.
    # Layout:
    #   root/<FruitType>/{Fresh,Rotten,Formalin-mixed}
    #   root/Fruits Original/<FruitType>/{Fresh,Rotten,Formalin-mixed}
    for fruit_dir in root.iterdir():
        if not fruit_dir.is_dir() or fruit_dir.name.startswith("."):
            continue
        if fruit_dir.name == "Fruits Original":
            for ft in fruit_dir.iterdir():
                if not ft.is_dir() or ft.name.startswith("."):
                    continue
                for state_folder, token in states.items():
                    p = ft / state_folder
                    if not p.is_dir():
                        continue
                    class_imgs[token].extend(list(iter_images_recursively(p)))
        else:
            for state_folder, token in states.items():
                p = fruit_dir / state_folder
                if not p.is_dir():
                    continue
                class_imgs[token].extend(list(iter_images_recursively(p)))

    classes = sorted([c for c in class_imgs.keys() if class_imgs[c]])
    if not classes:
        raise RuntimeError(f"No images collected for FruitVision under: {root}")

    ensure_dirs(main_dir, classes, variant=variant)
    write_labelmap(main_dir, classes)

    categories = [{"id": big_cat_id(i), "name": classes[i - 1], "supercategory": "fruit"} for i in range(1, len(classes) + 1)]
    coco_by_split = build_coco_template(f"{root.name} (standardized)", categories, splits)

    rng = random.Random(seed)
    per_class_split_imgs: dict[str, dict[str, list[Path]]] = {c: {s: [] for s in splits} for c in classes}
    for cls in classes:
        imgs = sorted(class_imgs[cls])
        rng.shuffle(imgs)
        n = len(imgs)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_train = max(0, min(n, n_train))
        n_val = max(0, min(n - n_train, n_val))
        # Remaining to test
        train_imgs = imgs[:n_train]
        val_imgs = imgs[n_train : n_train + n_val]
        test_imgs = imgs[n_train + n_val :]
        per_class_split_imgs[cls]["train"] = train_imgs
        per_class_split_imgs[cls]["val"] = val_imgs
        per_class_split_imgs[cls]["test"] = test_imgs

    image_id = 1000000000
    ann_id = 3000000000
    per_class_sets: dict[str, dict[str, list[str]]] = {c: {s: [] for s in splits} for c in classes}

    for cls in classes:
        label_id = classes.index(cls) + 1
        cat_id = big_cat_id(label_id)
        for split in splits:
            for src_img in per_class_split_imgs[cls][split]:
                try:
                    with Image.open(src_img) as im:
                        w, h = im.size
                except Exception:
                    continue

                u, new_name, new_stem = new_image_name(src_img)
                dst_img = main_dir / cls / variant / "images" / new_name
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                if not dst_img.exists():
                    shutil.copy2(src_img, dst_img)

                fmt = image_format_from_suffix(dst_img)
                size_bytes = dst_img.stat().st_size
                ann_area = float(w * h)

                image_id_local = image_id
                ann_id_local = ann_id
                image_id += 1
                ann_id += 1

                csv_path = main_dir / cls / variant / "csv" / f"{new_stem}.csv"
                json_path = main_dir / cls / variant / "json" / f"{new_stem}.json"
                write_per_image_csv(csv_path, new_stem, w, h, label_id, u)

                write_per_image_json(
                    json_path,
                    image_id=image_id_local,
                    w=w,
                    h=h,
                    file_name=new_name,
                    size_bytes=size_bytes,
                    fmt=fmt,
                    src_original_filename=src_img.name,
                    cat_id=cat_id,
                    cls_name=cls,
                    ann_id=ann_id_local,
                    label_license=license_info,
                    year=year,
                    contributor=contributor,
                    source=source_tag,
                    annotation_area=ann_area,
                )

                per_class_sets[cls][split].append(new_stem)

                coco_by_split[split]["images"].append({"id": image_id_local, "width": w, "height": h, "file_name": new_name})
                coco_by_split[split]["annotations"].append(
                    {"id": ann_id_local, "image_id": image_id_local, "category_id": cat_id, "bbox": [0, 0, w, h], "area": float(w * h), "iscrowd": 0}
                )

    # Write sets
    for cls in classes:
        sets_dir = main_dir / cls / variant / "sets"
        all_stems: list[str] = []
        for split in splits:
            stems = list(dict.fromkeys(per_class_sets[cls][split]))
            (sets_dir / f"{split}.txt").write_text("\n".join(stems) + ("\n" if stems else ""), encoding="utf-8")
            all_stems.extend(stems)
        all_stems = list(dict.fromkeys(all_stems))
        (sets_dir / "all.txt").write_text("\n".join(all_stems) + ("\n" if all_stems else ""), encoding="utf-8")

    for split in splits:
        write_combined_coco(ann_dir, coco_by_split, split)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        required=True,
        choices=["classification_from_folders", "multi_from_filename", "fruitvision_from_nested_states"],
    )
    parser.add_argument("--root", required=True, help="Dataset root path")
    parser.add_argument("--main-dir", default="fruits", help="Main standardized directory name inside root")
    parser.add_argument("--variant", default="color", help="Variant name (color/grayscale/...)")

    parser.add_argument("--train-dir", default="Training")
    parser.add_argument("--val-dir", default=None)
    parser.add_argument("--test-dir", default="Test")

    parser.add_argument("--image-dir", default="test-multiple_fruits", help="For multi_from_filename")

    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--assume-size", default=None, help="For fixed-size datasets: W,H")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="For fruitvision nested split")

    parser.add_argument("--license-name", default="CC BY-SA 4.0")
    parser.add_argument("--license-url", default="https://creativecommons.org/licenses/by-sa/4.0/")
    parser.add_argument("--source-tag", default="standardized_from_classification")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--contributor", default="standardization")
    parser.add_argument("--force", action="store_true", help="Overwrite outputs if exist")

    args = parser.parse_args()

    root = Path(args.root).resolve()
    main_dir = root / args.main_dir
    variant = args.variant
    force = bool(args.force)
    license_info = LicenseInfo(args.license_name, args.license_url)

    assume_size = None
    if args.assume_size:
        w_s, h_s = args.assume_size.split(",", 1)
        assume_size = (int(w_s), int(h_s))

    if args.mode == "classification_from_folders":
        classification_from_folders(
            root=root,
            train_dir=args.train_dir,
            val_dir=args.val_dir,
            test_dir=args.test_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
            main_dir=main_dir,
            variant=variant,
            assume_size=assume_size,
            license_info=license_info,
            source_tag=args.source_tag,
            year=args.year,
            contributor=args.contributor,
            force=force,
        )
    elif args.mode == "multi_from_filename":
        multi_from_filename(
            root=root,
            image_dir=args.image_dir,
            main_dir=main_dir,
            variant=variant,
            seed=args.seed,
            val_ratio=args.val_ratio,
            license_info=license_info,
            source_tag=args.source_tag,
            year=args.year,
            contributor=args.contributor,
            force=force,
        )
    elif args.mode == "fruitvision_from_nested_states":
        fruitvision_from_nested_states(
            root=root,
            main_dir=main_dir,
            variant=variant,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            license_info=license_info,
            source_tag=args.source_tag,
            year=args.year,
            contributor=args.contributor,
            force=force,
        )
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()

