"""Lightweight local YOLO bounding-box annotation tool.

Serves a Flask + HTML5 Canvas annotation studio for labeling images in standard
YOLO format (<class_id> <x_center> <y_center> <width> <height>), managing
classes.txt, and exporting train/val splits with data.yaml for Ultralytics YOLO.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
import shutil
import threading
from urllib.parse import quote
import webbrowser
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml
from flask import Flask, Response, jsonify, render_template, request, send_file
from PIL import Image

from ncnn_detector import Detection, NcnnYoloDetector, discover_ncnn_model

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
EXCLUDED_DIR_NAMES = {
    "__pycache__",
    "dataset",
    "labels",
    "node_modules",
    "static",
    "templates",
    "tests",
    "yolo_dataset",
}
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def _natural_sort_key(text: str) -> list[Any]:
    """Return a natural sort key splitting digits and text."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


@dataclass(frozen=True)
class YoloBox:
    """Normalized YOLO bounding box."""

    class_id: int
    xc: float
    yc: float
    w: float
    h: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "xc": round(self.xc, 6),
            "yc": round(self.yc, 6),
            "w": round(self.w, 6),
            "h": round(self.h, 6),
        }

    def to_yolo_line(self) -> str:
        return f"{self.class_id} {self.xc:.6f} {self.yc:.6f} {self.w:.6f} {self.h:.6f}"


def parse_yolo_lines(content: str) -> list[YoloBox]:
    """Parse normalized YOLO bounding-box lines defensively."""
    boxes: list[YoloBox] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(parts[0])
            xc = float(parts[1])
            yc = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
        except ValueError:
            continue
        if class_id < 0 or not all(math.isfinite(v) for v in (xc, yc, w, h)):
            continue
        xc = _clamp01(xc)
        yc = _clamp01(yc)
        w = _clamp01(w)
        h = _clamp01(h)
        if w <= 0.0 or h <= 0.0:
            continue
        boxes.append(YoloBox(class_id=class_id, xc=xc, yc=yc, w=w, h=h))
    return boxes


def validate_box_payload(raw: dict[str, Any]) -> Optional[YoloBox]:
    """Validate and normalize a box dictionary from an API payload."""
    try:
        class_id = int(raw["class_id"])
        xc = float(raw["xc"])
        yc = float(raw["yc"])
        w = float(raw["w"])
        h = float(raw["h"])
    except (KeyError, TypeError, ValueError):
        return None
    if class_id < 0 or not all(math.isfinite(v) for v in (xc, yc, w, h)):
        return None
    x1 = _clamp01(xc - w / 2.0)
    y1 = _clamp01(yc - h / 2.0)
    x2 = _clamp01(xc + w / 2.0)
    y2 = _clamp01(yc + h / 2.0)
    norm_w = x2 - x1
    norm_h = y2 - y1
    if norm_w <= 1e-6 or norm_h <= 1e-6:
        return None
    return YoloBox(
        class_id=class_id,
        xc=(x1 + x2) / 2.0,
        yc=(y1 + y2) / 2.0,
        w=norm_w,
        h=norm_h,
    )


class AnnotationStore:
    """Thread-safe manager for workspace images, YOLO labels, and classes."""

    def __init__(
        self,
        images_dir: Path,
        labels_dir: Optional[Path] = None,
        classes_file: Optional[Path] = None,
        recursive: bool = True,
    ) -> None:
        self._custom_labels_dir = labels_dir is not None
        self._custom_classes_file = classes_file is not None
        self.images_dir = images_dir.resolve()
        self.labels_dir = (labels_dir if labels_dir is not None else self.images_dir / "labels").resolve()
        self.recursive = recursive
        self._lock = threading.RLock()

        if classes_file is not None:
            self.classes_file = classes_file.resolve()
        else:
            self.classes_file = self._resolve_default_classes_file()

        self._dim_cache: dict[str, tuple[int, int]] = {}
        self._images: list[str] = []
        self._classes: list[str] = []
        self.reload()

    def _resolve_default_classes_file(self) -> Path:
        root_classes = self.images_dir / "classes.txt"
        label_classes = self.labels_dir / "classes.txt"
        return label_classes if (not root_classes.exists() and label_classes.exists()) else root_classes

    def set_images_dir(
        self,
        new_images_dir: Path,
        recursive: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Switch the active images directory and rescan images/labels/classes."""
        resolved = new_images_dir.expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Directory does not exist: {resolved}")
        if not resolved.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {resolved}")

        with self._lock:
            self.images_dir = resolved
            if not self._custom_labels_dir:
                self.labels_dir = (self.images_dir / "labels").resolve()
            if not self._custom_classes_file:
                self.classes_file = self._resolve_default_classes_file()
            if recursive is not None:
                self.recursive = bool(recursive)
            self._dim_cache.clear()
            self.reload()
            return {
                "images_dir": str(self.images_dir),
                "labels_dir": str(self.labels_dir),
                "classes_file": str(self.classes_file),
                "recursive": self.recursive,
                "total_images": len(self._images),
            }

    def reload(self) -> None:
        """Rescan images and reload classes.txt."""
        with self._lock:
            self._classes = self._load_classes()
            self._images = self._scan_images()
            self._sync_classes_from_labels()

    def _load_classes(self) -> list[str]:
        if not self.classes_file.exists():
            return []
        lines = [line.strip() for line in self.classes_file.read_text(encoding="utf-8").splitlines()]
        return [line for line in lines if line]

    def _save_classes(self) -> None:
        self.classes_file.parent.mkdir(parents=True, exist_ok=True)
        content = "\n".join(self._classes) + ("\n" if self._classes else "")
        self.classes_file.write_text(content, encoding="utf-8")

    def _is_excluded_dir(self, dir_path: Path) -> bool:
        resolved = dir_path.resolve()
        if resolved != self.images_dir and resolved == self.labels_dir:
            return True
        name = dir_path.name
        if name.startswith("."):
            return True
        if name in EXCLUDED_DIR_NAMES or name.startswith("yolo_dataset") or name.endswith("_ncnn_model") or name == "ncnn_model":
            return True
        return False

    def _scan_images(self) -> list[str]:
        found: list[str] = []
        if not self.images_dir.exists():
            return found

        if self.recursive:
            for root, dirs, files in os.walk(self.images_dir):
                root_path = Path(root)
                dirs[:] = sorted(
                    d for d in dirs if not self._is_excluded_dir(root_path / d)
                )
                for filename in files:
                    file_path = root_path / filename
                    if file_path.suffix.lower() in IMAGE_EXTENSIONS:
                        rel = file_path.relative_to(self.images_dir).as_posix()
                        found.append(rel)
        else:
            for file_path in self.images_dir.iterdir():
                if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                    found.append(file_path.name)

        found.sort(key=_natural_sort_key)
        return found

    def _sync_classes_from_labels(self) -> None:
        max_id = -1
        for rel_path in self._images:
            boxes, _ = self._read_boxes_for_image(rel_path)
            for box in boxes:
                if box.class_id > max_id:
                    max_id = box.class_id
        if max_id >= len(self._classes):
            while len(self._classes) <= max_id:
                self._classes.append(f"class_{len(self._classes)}")
            self._save_classes()

    def resolve_image_path(self, rel_path: str) -> Path:
        """Resolve a relative image path safely within images_dir."""
        clean_rel = rel_path.lstrip("/")
        candidate = (self.images_dir / clean_rel).resolve()
        if not candidate.is_relative_to(self.images_dir) or candidate == self.images_dir:
            raise ValueError("Invalid image path")
        if candidate.suffix.lower() not in IMAGE_EXTENSIONS or not candidate.is_file():
            raise FileNotFoundError(rel_path)
        return candidate

    def primary_label_path(self, rel_path: str) -> Path:
        rel_obj = Path(rel_path)
        return self.labels_dir / rel_obj.with_suffix(".txt")

    def _read_label_path_for_image(self, rel_path: str) -> Optional[Path]:
        primary = self.primary_label_path(rel_path)
        if primary.exists():
            return primary
        if self.labels_dir != self.images_dir:
            fallback = (self.images_dir / rel_path).with_suffix(".txt")
            if fallback.exists():
                return fallback
        return None

    def _read_boxes_for_image(self, rel_path: str) -> tuple[list[YoloBox], str]:
        label_path = self._read_label_path_for_image(rel_path)
        if label_path is None:
            return [], "unlabeled"
        boxes = parse_yolo_lines(label_path.read_text(encoding="utf-8", errors="ignore"))
        status = "labeled" if boxes else "empty"
        return boxes, status

    def _image_dimensions(self, rel_path: str) -> tuple[int, int]:
        cached = self._dim_cache.get(rel_path)
        if cached is not None:
            return cached
        full_path = self.resolve_image_path(rel_path)
        with Image.open(full_path) as img:
            size = (img.width, img.height)
        self._dim_cache[rel_path] = size
        return size

    def list_images(self) -> list[dict[str, Any]]:
        with self._lock:
            items: list[dict[str, Any]] = []
            for rel_path in self._images:
                try:
                    width, height = self._image_dimensions(rel_path)
                except OSError:
                    continue
                boxes, status = self._read_boxes_for_image(rel_path)
                items.append(
                    {
                        "path": rel_path,
                        "name": Path(rel_path).name,
                        "width": width,
                        "height": height,
                        "status": status,
                        "box_count": len(boxes),
                    }
                )
            return items

    def get_annotations(self, rel_path: str) -> dict[str, Any]:
        with self._lock:
            self.resolve_image_path(rel_path)
            width, height = self._image_dimensions(rel_path)
            boxes, status = self._read_boxes_for_image(rel_path)
            label_path = self._read_label_path_for_image(rel_path) or self.primary_label_path(rel_path)
            try:
                label_rel = label_path.relative_to(self.images_dir).as_posix()
            except ValueError:
                label_rel = str(label_path)
            return {
                "path": rel_path,
                "width": width,
                "height": height,
                "status": status,
                "label_file": label_rel,
                "boxes": [box.to_dict() for box in boxes],
            }

    def save_annotations(
        self,
        rel_path: str,
        raw_boxes: list[dict[str, Any]],
        mark_empty: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            self.resolve_image_path(rel_path)
            parsed: list[YoloBox] = []
            max_class_id = -1
            for item in raw_boxes:
                box = validate_box_payload(item)
                if box is None:
                    raise ValueError(f"Invalid bounding box payload: {item}")
                parsed.append(box)
                if box.class_id > max_class_id:
                    max_class_id = box.class_id

            if max_class_id >= len(self._classes):
                raise ValueError(f"Unknown class_id {max_class_id}")

            primary = self.primary_label_path(rel_path)
            if parsed:
                primary.parent.mkdir(parents=True, exist_ok=True)
                content = "\n".join(box.to_yolo_line() for box in parsed) + "\n"
                primary.write_text(content, encoding="utf-8")
                status = "labeled"
            elif mark_empty:
                primary.parent.mkdir(parents=True, exist_ok=True)
                primary.write_text("", encoding="utf-8")
                status = "empty"
            else:
                if primary.exists():
                    primary.unlink()
                status = "unlabeled"

            return {
                "path": rel_path,
                "status": status,
                "box_count": len(parsed),
                "boxes": [box.to_dict() for box in parsed],
            }

    def get_classes(self) -> list[str]:
        with self._lock:
            return list(self._classes)

    def add_class(self, name: str) -> list[str]:
        clean = name.strip()
        if not clean:
            raise ValueError("Class name cannot be empty")
        with self._lock:
            if clean in self._classes:
                raise ValueError(f"Class '{clean}' already exists")
            self._classes.append(clean)
            self._save_classes()
            return list(self._classes)

    def rename_class(self, class_id: int, name: str) -> list[str]:
        clean = name.strip()
        if not clean:
            raise ValueError("Class name cannot be empty")
        with self._lock:
            if not (0 <= class_id < len(self._classes)):
                raise IndexError("Class ID out of range")
            if clean in self._classes and self._classes[class_id] != clean:
                raise ValueError(f"Class '{clean}' already exists")
            self._classes[class_id] = clean
            self._save_classes()
            return list(self._classes)

    def count_class_usage(self, class_id: int) -> tuple[int, int]:
        """Return (box_count, image_count) referencing class_id."""
        box_count = 0
        image_count = 0
        for rel_path in self._images:
            boxes, _ = self._read_boxes_for_image(rel_path)
            hits = sum(1 for b in boxes if b.class_id == class_id)
            if hits:
                box_count += hits
                image_count += 1
        return box_count, image_count

    def delete_class(self, class_id: int, force: bool = False) -> list[str]:
        """Delete a class and shift higher class IDs down across label files."""
        with self._lock:
            if not (0 <= class_id < len(self._classes)):
                raise IndexError("Class ID out of range")
            box_count, image_count = self.count_class_usage(class_id)
            if box_count > 0 and not force:
                raise RuntimeError(
                    f"Class is used by {box_count} box(es) in {image_count} image(s)"
                )

            # Rewrite any primary or fallback label files so class indices stay valid.
            for rel_path in self._images:
                label_path = self._read_label_path_for_image(rel_path)
                if label_path is None:
                    continue
                boxes = parse_yolo_lines(label_path.read_text(encoding="utf-8", errors="ignore"))
                changed = False
                updated: list[YoloBox] = []
                for box in boxes:
                    if box.class_id == class_id:
                        changed = True
                        continue
                    if box.class_id > class_id:
                        changed = True
                        updated.append(
                            YoloBox(
                                class_id=box.class_id - 1,
                                xc=box.xc,
                                yc=box.yc,
                                w=box.w,
                                h=box.h,
                            )
                        )
                    else:
                        updated.append(box)
                if changed:
                    target = self.primary_label_path(rel_path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    text = "\n".join(b.to_yolo_line() for b in updated) + ("\n" if updated else "")
                    target.write_text(text, encoding="utf-8")

            self._classes.pop(class_id)
            self._save_classes()
            return list(self._classes)

    def load_coco_classes(self, remap_existing: bool = True) -> dict[str, Any]:
        """Load the 80 COCO classes and remap matching existing class IDs."""
        with self._lock:
            coco_lookup = {name.lower(): idx for idx, name in enumerate(COCO_CLASSES)}
            target_classes = list(COCO_CLASSES)
            id_map: dict[int, int] = {}

            for old_id, old_name in enumerate(self._classes):
                key = old_name.strip().lower()
                if key in coco_lookup:
                    id_map[old_id] = coco_lookup[key]
                else:
                    if old_name not in target_classes:
                        target_classes.append(old_name)
                    id_map[old_id] = target_classes.index(old_name)

            remapped_boxes = 0
            remapped_files = 0
            needs_remap = remap_existing and any(old != new for old, new in id_map.items())

            if needs_remap:
                for rel_path in self._images:
                    label_path = self._read_label_path_for_image(rel_path)
                    if label_path is None:
                        continue
                    boxes = parse_yolo_lines(label_path.read_text(encoding="utf-8", errors="ignore"))
                    file_changed = False
                    updated: list[YoloBox] = []
                    for box in boxes:
                        new_id = id_map.get(box.class_id, box.class_id)
                        if new_id != box.class_id:
                            file_changed = True
                            remapped_boxes += 1
                        updated.append(
                            YoloBox(
                                class_id=new_id,
                                xc=box.xc,
                                yc=box.yc,
                                w=box.w,
                                h=box.h,
                            )
                        )
                    if file_changed:
                        remapped_files += 1
                        target = self.primary_label_path(rel_path)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        text = "\n".join(b.to_yolo_line() for b in updated) + ("\n" if updated else "")
                        target.write_text(text, encoding="utf-8")

            self._classes = target_classes
            self._save_classes()
            return {
                "classes": list(self._classes),
                "remapped_boxes": remapped_boxes,
                "remapped_files": remapped_files,
                "mapping": {str(k): v for k, v in id_map.items() if k != v},
            }

    def _read_external_val_classes(
        self,
        val_root: Path,
        val_images_dir: Path,
        val_labels_dir: Path,
    ) -> list[str]:
        """Read class names from classes.txt or data.yaml for an external validation folder."""
        txt_candidates = [
            val_root / "classes.txt",
            val_images_dir / "classes.txt",
            val_labels_dir / "classes.txt",
        ]
        for txt_path in txt_candidates:
            if txt_path.is_file():
                lines = [line.strip() for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()]
                names = [line for line in lines if line]
                if names:
                    return names

        yaml_candidates = [
            val_root / "data.yaml",
            val_root.parent / "data.yaml",
            val_root.parent.parent / "data.yaml",
        ]
        for ypath in yaml_candidates:
            if ypath.is_file():
                loaded = yaml.safe_load(ypath.read_text(encoding="utf-8", errors="ignore")) or {}
                raw_names = loaded.get("names") if isinstance(loaded, dict) else None
                if isinstance(raw_names, list):
                    names = [str(n).strip() for n in raw_names if str(n).strip()]
                    if names:
                        return names
                if isinstance(raw_names, dict):
                    pairs: list[tuple[int, str]] = []
                    for k, v in raw_names.items():
                        try:
                            pairs.append((int(k), str(v).strip()))
                        except (TypeError, ValueError):
                            continue
                    pairs.sort(key=lambda item: item[0])
                    if pairs:
                        max_idx = pairs[-1][0]
                        ordered = [f"class_{i}" for i in range(max_idx + 1)]
                        for idx, cname in pairs:
                            if idx >= 0 and cname:
                                ordered[idx] = cname
                        return ordered
        return []

    def _collect_external_val_items(
        self,
        val_dir: Path,
        include_empty: bool,
        include_unlabeled: bool,
    ) -> tuple[Path, list[tuple[str, list[YoloBox]]]]:
        """Scan an external pre-labelled validation folder without modifying it."""
        val_root = val_dir.expanduser().resolve()
        if not val_root.exists():
            raise ValueError(f"Validation directory does not exist: {val_root}")
        if not val_root.is_dir():
            raise ValueError(f"Validation path is not a directory: {val_root}")

        if (val_root / "images").is_dir() and (val_root / "labels").is_dir():
            val_images_dir = (val_root / "images").resolve()
            val_labels_dir = (val_root / "labels").resolve()
        elif val_root.name == "images" and (val_root.parent / "labels").is_dir():
            val_images_dir = val_root
            val_labels_dir = (val_root.parent / "labels").resolve()
        elif (
            val_root.parent.name == "images"
            and (val_root.parent.parent / "labels" / val_root.name).is_dir()
        ):
            val_images_dir = val_root
            val_labels_dir = (val_root.parent.parent / "labels" / val_root.name).resolve()
        else:
            val_images_dir = val_root
            val_labels_dir = (val_root / "labels").resolve()

        ext_classes = self._read_external_val_classes(val_root, val_images_dir, val_labels_dir)
        train_class_lookup = {name.strip().lower(): idx for idx, name in enumerate(self._classes)}

        found_rel: list[str] = []
        for root, dirs, files in os.walk(val_images_dir):
            root_path = Path(root)
            filtered_dirs: list[str] = []
            for d in sorted(dirs):
                d_path = (root_path / d).resolve()
                if d_path == val_labels_dir:
                    continue
                if d.startswith(".") or d in EXCLUDED_DIR_NAMES or d.startswith("yolo_dataset") or d.endswith("_ncnn_model") or d == "ncnn_model":
                    continue
                filtered_dirs.append(d)
            dirs[:] = filtered_dirs
            for filename in files:
                fpath = root_path / filename
                if fpath.suffix.lower() in IMAGE_EXTENSIONS:
                    found_rel.append(fpath.relative_to(val_images_dir).as_posix())
        found_rel.sort(key=_natural_sort_key)

        val_items: list[tuple[str, list[YoloBox]]] = []
        for rel_path in found_rel:
            primary_lbl = val_labels_dir / Path(rel_path).with_suffix(".txt")
            fallback_lbl = (val_images_dir / rel_path).with_suffix(".txt")
            lbl_path = primary_lbl if primary_lbl.exists() else (fallback_lbl if fallback_lbl.exists() else None)
            if lbl_path is None:
                if include_unlabeled:
                    val_items.append((rel_path, []))
                continue

            raw_boxes = parse_yolo_lines(lbl_path.read_text(encoding="utf-8", errors="ignore"))
            if not raw_boxes:
                if include_empty:
                    val_items.append((rel_path, []))
                continue

            mapped_boxes: list[YoloBox] = []
            for box in raw_boxes:
                target_cid = box.class_id
                if ext_classes:
                    if not (0 <= box.class_id < len(ext_classes)):
                        raise ValueError(
                            f"Validation label '{rel_path}' references class_id {box.class_id}, "
                            f"which is out of range for validation classes ({len(ext_classes)})"
                        )
                    cname = ext_classes[box.class_id]
                    key = cname.strip().lower()
                    if key not in train_class_lookup:
                        raise ValueError(
                            f"Validation class '{cname}' (in '{rel_path}') is not defined in training classes"
                        )
                    target_cid = train_class_lookup[key]
                elif not (0 <= box.class_id < len(self._classes)):
                    raise ValueError(
                        f"Validation label '{rel_path}' references class_id {box.class_id}, "
                        f"which is not in training classes (0..{max(0, len(self._classes) - 1)})"
                    )
                mapped_boxes.append(
                    YoloBox(
                        class_id=target_cid,
                        xc=box.xc,
                        yc=box.yc,
                        w=box.w,
                        h=box.h,
                    )
                )
            val_items.append((rel_path, mapped_boxes))

        if not val_items:
            raise ValueError(f"No eligible validation images found in: {val_root}")
        return val_images_dir, val_items

    def export_dataset(
        self,
        output_dir_name: str = "yolo_dataset",
        val_ratio: float = 0.2,
        include_empty: bool = True,
        include_unlabeled: bool = False,
        seed: int = 42,
        create_zip: bool = False,
        include_path: bool = False,
        val_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Export an Ultralytics-ready train/val dataset with data.yaml."""
        clean_name = output_dir_name.strip() or "yolo_dataset"
        out_dir = (self.images_dir / clean_name).resolve()
        if not out_dir.is_relative_to(self.images_dir) or out_dir == self.images_dir:
            raise ValueError("Output directory must be a subfolder inside images_dir")
        if out_dir == self.labels_dir:
            raise ValueError("Output directory cannot be the same as labels_dir")

        if val_dir is None and not (0.0 <= val_ratio < 1.0):
            raise ValueError("val_ratio must be in [0.0, 1.0)")

        with self._lock:
            eligible: list[tuple[str, list[YoloBox]]] = []
            for rel_path in self._images:
                boxes, status = self._read_boxes_for_image(rel_path)
                if status == "labeled":
                    eligible.append((rel_path, boxes))
                elif status == "empty" and include_empty:
                    eligible.append((rel_path, []))
                elif status == "unlabeled" and include_unlabeled:
                    eligible.append((rel_path, []))

            if not eligible:
                raise ValueError("No eligible images to export")

            resolved_val_dir: Optional[Path] = None
            val_images_root: Optional[Path] = None
            if val_dir is not None:
                resolved_val_dir = val_dir.expanduser().resolve()
                if out_dir == resolved_val_dir or resolved_val_dir.is_relative_to(out_dir):
                    raise ValueError("Output directory cannot overlap with validation directory")
                val_images_root, val_items = self._collect_external_val_items(
                    resolved_val_dir,
                    include_empty=include_empty,
                    include_unlabeled=include_unlabeled,
                )
                train_items = list(eligible)
            else:
                rng = random.Random(seed)
                shuffled = list(eligible)
                rng.shuffle(shuffled)

                if len(shuffled) == 1 or val_ratio == 0.0:
                    val_count = 0
                else:
                    val_count = max(1, min(len(shuffled) - 1, round(len(shuffled) * val_ratio)))

                val_items = shuffled[:val_count]
                train_items = shuffled[val_count:]

            if out_dir.exists():
                shutil.rmtree(out_dir)

            for split in ("train", "val"):
                (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
                (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

            total_boxes = 0
            used_names: dict[str, set[str]] = {"train": set(), "val": set()}

            def _copy_split(
                items: list[tuple[str, list[YoloBox]]],
                split: str,
                source_root: Optional[Path] = None,
            ) -> None:
                nonlocal total_boxes
                for rel_path, boxes in items:
                    src_img = (
                        (source_root / rel_path).resolve()
                        if source_root is not None
                        else self.resolve_image_path(rel_path)
                    )
                    # Flatten safely with prefix if duplicate basenames exist in subfolders.
                    base_name = src_img.name
                    if base_name in used_names[split]:
                        base_name = rel_path.replace("/", "__")
                    used_names[split].add(base_name)

                    dst_img = out_dir / "images" / split / base_name
                    dst_lbl = out_dir / "labels" / split / Path(base_name).with_suffix(".txt")
                    shutil.copy2(src_img, dst_img)
                    lbl_text = "\n".join(b.to_yolo_line() for b in boxes) + ("\n" if boxes else "")
                    dst_lbl.write_text(lbl_text, encoding="utf-8")
                    total_boxes += len(boxes)

            _copy_split(train_items, "train")
            _copy_split(val_items, "val", source_root=val_images_root)

            data_yaml: dict[str, Any] = {}
            if include_path:
                data_yaml["path"] = str(out_dir)
            data_yaml.update(
                {
                    "train": "images/train",
                    "val": "images/val",
                    "nc": len(self._classes),
                    "names": {idx: name for idx, name in enumerate(self._classes)},
                }
            )
            yaml_path = out_dir / "data.yaml"
            yaml_path.write_text(
                yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

            zip_path: Optional[Path] = None
            if create_zip:
                zip_path = (out_dir.parent / f"{out_dir.name}.zip").resolve()
                if not zip_path.is_relative_to(self.images_dir):
                    raise ValueError("Zip output must be inside images_dir")
                tmp_zip = zip_path.with_suffix(".zip.tmp")
                with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for file_path in sorted(out_dir.rglob("*")):
                        if file_path.is_file():
                            arcname = file_path.relative_to(out_dir.parent).as_posix()
                            zf.write(file_path, arcname=arcname)
                tmp_zip.replace(zip_path)

            return {
                "output_dir": str(out_dir),
                "yaml_path": str(yaml_path),
                "zip_path": str(zip_path) if zip_path is not None else None,
                "zip_name": zip_path.name if zip_path is not None else None,
                "val_dir": str(resolved_val_dir) if resolved_val_dir is not None else None,
                "train_count": len(train_items),
                "val_count": len(val_items),
                "total_boxes": total_boxes,
                "nc": len(self._classes),
            }

    def _resolve_detection_class_id(
        self,
        detection: Detection,
        model_classes: list[str],
    ) -> int:
        """Map a detector class ID/name onto store._classes, extending classes.txt if needed."""
        if not self._classes and model_classes:
            self._classes = list(model_classes)
            self._save_classes()

        cname = detection.class_name
        if not cname and 0 <= detection.class_id < len(model_classes):
            cname = model_classes[detection.class_id]

        if cname:
            key = cname.strip().lower()
            for idx, existing in enumerate(self._classes):
                if existing.strip().lower() == key:
                    return idx
            self._classes.append(cname.strip())
            self._save_classes()
            return len(self._classes) - 1

        if detection.class_id >= len(self._classes):
            while len(self._classes) <= detection.class_id:
                self._classes.append(f"class_{len(self._classes)}")
            self._save_classes()
        return detection.class_id

    def auto_annotate(
        self,
        detector: Any,
        target_paths: Optional[list[str]] = None,
        overwrite: bool = False,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        mark_empty: bool = False,
    ) -> dict[str, Any]:
        """Run NCNN inference and save YOLO label files without exporting a dataset."""
        with self._lock:
            if target_paths is None:
                candidates = list(self._images)
            else:
                candidates = []
                for rel_path in target_paths:
                    self.resolve_image_path(rel_path)
                    candidates.append(rel_path)

            model_classes = list(getattr(getattr(detector, "files", None), "class_names", []) or [])
            if not self._classes and model_classes:
                self._classes = list(model_classes)
                self._save_classes()

        processed = 0
        annotated = 0
        skipped = 0
        zero_detections = 0
        marked_empty = 0
        total_boxes = 0
        errors: list[dict[str, str]] = []

        for rel_path in candidates:
            with self._lock:
                _, status = self._read_boxes_for_image(rel_path)
                if not overwrite and status != "unlabeled":
                    skipped += 1
                    continue
                img_path = self.resolve_image_path(rel_path)

            processed += 1
            try:
                detections = detector.predict(
                    img_path,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append({"path": rel_path, "error": str(exc)})
                continue

            with self._lock:
                payload_boxes: list[dict[str, Any]] = []
                for det in detections:
                    target_cid = self._resolve_detection_class_id(det, model_classes)
                    payload_boxes.append(det.to_box_payload(target_class_id=target_cid))

                if payload_boxes:
                    saved = self.save_annotations(rel_path, payload_boxes, mark_empty=False)
                    annotated += 1
                    total_boxes += saved["box_count"]
                elif mark_empty:
                    self.save_annotations(rel_path, [], mark_empty=True)
                    marked_empty += 1
                else:
                    zero_detections += 1
                    if overwrite:
                        # Clear any stale label file when re-annotating finds nothing.
                        self.save_annotations(rel_path, [], mark_empty=False)

        return {
            "processed": processed,
            "annotated": annotated,
            "skipped": skipped,
            "zero_detections": zero_detections,
            "marked_empty": marked_empty,
            "total_boxes": total_boxes,
            "classes": self.get_classes(),
            "errors": errors,
        }


def _has_ncnn_files(folder: Path) -> bool:
    """Return True if folder directly contains at least one .param and .bin file."""
    try:
        has_param = False
        has_bin = False
        for entry in folder.iterdir():
            if not entry.is_file():
                continue
            suffix = entry.suffix.lower()
            if suffix == ".param":
                has_param = True
            elif suffix == ".bin":
                has_bin = True
            if has_param and has_bin:
                return True
    except OSError:
        return False
    return False


def create_app(
    store: AnnotationStore,
    detector: Optional[Any] = None,
    startup_auto_annotate: Optional[dict[str, Any]] = None,
) -> Flask:
    """Create and configure the Flask application."""
    template_dir = Path(__file__).resolve().parent / "templates"
    app = Flask(__name__, template_folder=str(template_dir))
    app.config["JSON_SORT_KEYS"] = False
    ncnn_lock = threading.RLock()
    ncnn_state: dict[str, Any] = {
        "detector": detector,
        "startup_summary": startup_auto_annotate,
    }

    def _build_ncnn_info() -> dict[str, Any]:
        with ncnn_lock:
            active = ncnn_state["detector"]
            ncnn_files = getattr(active, "files", None)
            return {
                "configured": active is not None,
                "model_path": str(ncnn_files.param_path.parent) if ncnn_files is not None else None,
                "param_file": str(ncnn_files.param_path) if ncnn_files is not None else None,
                "conf": getattr(active, "conf_threshold", None),
                "iou": getattr(active, "iou_threshold", None),
                "imgsz": getattr(active, "imgsz", None),
                "classes": list(ncnn_files.class_names) if ncnn_files is not None else [],
                "startup_summary": ncnn_state["startup_summary"],
            }

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/info")
    def api_info() -> Response:
        images = store.list_images()
        labeled = sum(1 for img in images if img["status"] == "labeled")
        empty = sum(1 for img in images if img["status"] == "empty")
        total_boxes = sum(img["box_count"] for img in images)
        return jsonify(
            {
                "images_dir": str(store.images_dir),
                "labels_dir": str(store.labels_dir),
                "classes_file": str(store.classes_file),
                "recursive": store.recursive,
                "total_images": len(images),
                "labeled_images": labeled,
                "empty_images": empty,
                "total_boxes": total_boxes,
                "classes": store.get_classes(),
                "ncnn": _build_ncnn_info(),
            }
        )

    @app.get("/api/images")
    def api_images() -> Response:
        return jsonify({"images": store.list_images()})

    @app.post("/api/rescan")
    def api_rescan() -> Response:
        store.reload()
        return jsonify(
            {
                "images": store.list_images(),
                "classes": store.get_classes(),
            }
        )

    @app.get("/api/image/<path:rel_path>")
    def api_image(rel_path: str) -> Response:
        try:
            img_path = store.resolve_image_path(rel_path)
        except ValueError:
            return jsonify({"error": "Invalid image path"}), 400
        except FileNotFoundError:
            return jsonify({"error": "Image not found"}), 404
        return send_file(img_path)

    @app.get("/api/annotations/<path:rel_path>")
    def api_get_annotations(rel_path: str) -> Response:
        try:
            payload = store.get_annotations(rel_path)
        except ValueError:
            return jsonify({"error": "Invalid image path"}), 400
        except FileNotFoundError:
            return jsonify({"error": "Image not found"}), 404
        return jsonify(payload)

    @app.put("/api/annotations/<path:rel_path>")
    def api_save_annotations(rel_path: str) -> Response:
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("boxes"), list):
            return jsonify({"error": "Expected JSON object with 'boxes' array"}), 400
        mark_empty = bool(body.get("mark_empty", False))
        try:
            result = store.save_annotations(rel_path, body["boxes"], mark_empty=mark_empty)
        except FileNotFoundError:
            return jsonify({"error": "Image not found"}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    @app.get("/api/classes")
    def api_get_classes() -> Response:
        return jsonify({"classes": store.get_classes()})

    @app.post("/api/classes")
    def api_add_class() -> Response:
        body = request.get_json(silent=True) or {}
        name = body.get("name", "")
        if not isinstance(name, str):
            return jsonify({"error": "Class name must be a string"}), 400
        try:
            classes = store.add_class(name)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"classes": classes}), 201

    @app.put("/api/classes/<int:class_id>")
    def api_rename_class(class_id: int) -> Response:
        body = request.get_json(silent=True) or {}
        name = body.get("name", "")
        if not isinstance(name, str):
            return jsonify({"error": "Class name must be a string"}), 400
        try:
            classes = store.rename_class(class_id, name)
        except IndexError as exc:
            return jsonify({"error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"classes": classes})

    @app.delete("/api/classes/<int:class_id>")
    def api_delete_class(class_id: int) -> Response:
        force = request.args.get("force", "0").lower() in ("1", "true", "yes")
        try:
            classes = store.delete_class(class_id, force=force)
        except IndexError as exc:
            return jsonify({"error": str(exc)}), 404
        except RuntimeError as exc:
            return jsonify({"error": str(exc), "in_use": True}), 409
        return jsonify({"classes": classes})

    @app.post("/api/classes/load-coco")
    def api_load_coco_classes() -> Response:
        body = request.get_json(silent=True) or {}
        remap = bool(body.get("remap", True))
        result = store.load_coco_classes(remap_existing=remap)
        return jsonify(result)

    @app.post("/api/export")
    def api_export() -> Response:
        body = request.get_json(silent=True) or {}
        output_dir = str(body.get("output_dir", "yolo_dataset"))
        try:
            val_ratio = float(body.get("val_ratio", 0.2))
            seed = int(body.get("seed", 42))
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid val_ratio or seed"}), 400
        include_empty = bool(body.get("include_empty", True))
        include_unlabeled = bool(body.get("include_unlabeled", False))
        create_zip = bool(body.get("create_zip", False))
        include_path = bool(body.get("include_path", False))
        val_dir_raw = body.get("val_dir")
        val_dir: Optional[Path] = None
        if isinstance(val_dir_raw, str) and val_dir_raw.strip():
            val_dir = Path(val_dir_raw.strip())
        try:
            summary = store.export_dataset(
                output_dir_name=output_dir,
                val_ratio=val_ratio,
                include_empty=include_empty,
                include_unlabeled=include_unlabeled,
                seed=seed,
                create_zip=create_zip,
                include_path=include_path,
                val_dir=val_dir,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if summary.get("zip_name"):
            zip_rel = Path(summary["zip_path"]).relative_to(store.images_dir).as_posix()
            summary["download_url"] = f"/api/export/download/{quote(zip_rel, safe='/')}"
        return jsonify(summary)

    @app.get("/api/export/download/<path:rel_path>")
    def api_download_export_zip(rel_path: str) -> Response:
        clean_rel = rel_path.lstrip("/")
        candidate = (store.images_dir / clean_rel).resolve()
        if (
            not candidate.is_relative_to(store.images_dir)
            or candidate == store.images_dir
            or candidate.suffix.lower() != ".zip"
            or not candidate.is_file()
        ):
            return jsonify({"error": "Export zip not found"}), 404
        return send_file(candidate, as_attachment=True, download_name=candidate.name)

    @app.get("/api/folders")
    def api_list_folders() -> Response:
        raw_path = request.args.get("path", "").strip()
        show_hidden = request.args.get("show_hidden", "0").lower() in ("1", "true", "yes")
        target = Path(raw_path).expanduser() if raw_path else store.images_dir
        try:
            resolved = target.resolve()
        except OSError as exc:
            return jsonify({"error": f"Invalid path: {exc}"}), 400
        if not resolved.exists() or not resolved.is_dir():
            return jsonify({"error": f"Directory not found: {resolved}"}), 404

        folders: list[dict[str, Any]] = []
        direct_images = 0
        try:
            entries = list(resolved.iterdir())
        except PermissionError as exc:
            return jsonify({"error": f"Permission denied: {exc}"}), 403

        for entry in entries:
            name = entry.name
            if not show_hidden and name.startswith("."):
                continue
            try:
                if entry.is_dir():
                    resolved_entry = entry.resolve()
                    folders.append(
                        {
                            "name": name,
                            "path": str(resolved_entry),
                            "has_ncnn": _has_ncnn_files(resolved_entry),
                        }
                    )
                elif entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
                    direct_images += 1
            except OSError:
                continue

        folders.sort(key=lambda item: _natural_sort_key(item["name"]))
        parent = str(resolved.parent) if resolved.parent != resolved else None

        shortcuts: list[dict[str, str]] = []
        seen_paths: set[str] = set()
        candidates = [
            ("Current", store.images_dir),
            ("App", Path(__file__).resolve().parent),
            ("Home", Path.home()),
        ]
        with ncnn_lock:
            active_det = ncnn_state["detector"]
            active_files = getattr(active_det, "files", None)
            if active_files is not None:
                candidates.insert(1, ("NCNN Model", active_files.param_path.parent))

        for label, path_obj in candidates:
            try:
                p_str = str(path_obj.resolve())
            except OSError:
                continue
            if p_str not in seen_paths and path_obj.is_dir():
                seen_paths.add(p_str)
                shortcuts.append({"label": label, "path": p_str})

        return jsonify(
            {
                "current": str(resolved),
                "parent": parent,
                "direct_images": direct_images,
                "has_ncnn_model": _has_ncnn_files(resolved),
                "folders": folders,
                "shortcuts": shortcuts,
            }
        )

    @app.post("/api/images-dir")
    def api_set_images_dir() -> Response:
        body = request.get_json(silent=True) or {}
        raw_path = body.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return jsonify({"error": "Folder path is required"}), 400

        recursive = body.get("recursive")
        if recursive is not None:
            recursive = bool(recursive)
        run_auto = bool(body.get("auto_annotate", False))

        try:
            folder_info = store.set_images_dir(Path(raw_path), recursive=recursive)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404
        except (NotADirectoryError, PermissionError, OSError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        auto_summary: Optional[dict[str, Any]] = None
        with ncnn_lock:
            active_detector = ncnn_state["detector"]
        if run_auto and active_detector is not None:
            auto_summary = store.auto_annotate(active_detector, overwrite=False)

        return jsonify(
            {
                **folder_info,
                "images": store.list_images(),
                "classes": store.get_classes(),
                "auto_annotate": auto_summary,
            }
        )

    @app.post("/api/ncnn-model")
    def api_set_ncnn_model() -> Response:
        body = request.get_json(silent=True) or {}
        raw_path = body.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return jsonify({"error": "NCNN model folder or .param path is required"}), 400

        with ncnn_lock:
            prev_det = ncnn_state["detector"]
            default_conf = getattr(prev_det, "conf_threshold", 0.25)
            default_iou = getattr(prev_det, "iou_threshold", 0.45)

        try:
            conf = float(body.get("conf", default_conf)) if body.get("conf") is not None else float(default_conf)
            iou = float(body.get("iou", default_iou)) if body.get("iou") is not None else float(default_iou)
            imgsz_raw = body.get("imgsz")
            imgsz = int(imgsz_raw) if imgsz_raw is not None else None
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid conf, iou, or imgsz parameter"}), 400

        if not (0.0 < conf <= 1.0):
            return jsonify({"error": "conf must be in (0.0, 1.0]"}), 400
        if not (0.0 < iou <= 1.0):
            return jsonify({"error": "iou must be in (0.0, 1.0]"}), 400
        if imgsz is not None and imgsz <= 0:
            return jsonify({"error": "imgsz must be a positive integer"}), 400

        classes_raw = body.get("classes_path")
        classes_path = Path(classes_raw) if isinstance(classes_raw, str) and classes_raw.strip() else None

        try:
            new_detector = NcnnYoloDetector(
                model_path=Path(raw_path),
                conf_threshold=conf,
                iou_threshold=iou,
                imgsz=imgsz,
                classes_path=classes_path,
            )
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404
        except (ValueError, RuntimeError, OSError) as exc:
            return jsonify({"error": str(exc)}), 400

        with ncnn_lock:
            ncnn_state["detector"] = new_detector
            ncnn_state["startup_summary"] = None

        run_auto = bool(body.get("auto_annotate", False))
        auto_summary: Optional[dict[str, Any]] = None
        if run_auto:
            auto_summary = store.auto_annotate(new_detector, overwrite=False)

        payload: dict[str, Any] = {
            "ncnn": _build_ncnn_info(),
            "auto_annotate": auto_summary,
        }
        if run_auto:
            payload["images"] = store.list_images()
            payload["classes"] = store.get_classes()
        return jsonify(payload)

    @app.post("/api/auto-annotate")
    def api_auto_annotate() -> Response:
        with ncnn_lock:
            active_detector = ncnn_state["detector"]
        if active_detector is None:
            return (
                jsonify(
                    {
                        "error": (
                            "No NCNN model configured. Choose an NCNN model folder in the UI, "
                            "start with --ncnn-model <path>, or place a *_ncnn_model folder in the workspace."
                        )
                    }
                ),
                400,
            )

        body = request.get_json(silent=True) or {}
        scope = str(body.get("scope", "unlabeled")).strip().lower()
        if scope not in {"unlabeled", "all", "single"}:
            return jsonify({"error": "scope must be 'unlabeled', 'all', or 'single'"}), 400

        conf_raw = body.get("conf")
        iou_raw = body.get("iou")
        try:
            conf = float(conf_raw) if conf_raw is not None else None
            iou = float(iou_raw) if iou_raw is not None else None
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid conf or iou threshold"}), 400

        if conf is not None and not (0.0 < conf <= 1.0):
            return jsonify({"error": "conf must be in (0.0, 1.0]"}), 400
        if iou is not None and not (0.0 < iou <= 1.0):
            return jsonify({"error": "iou must be in (0.0, 1.0]"}), 400

        mark_empty = bool(body.get("mark_empty", False))
        target_paths: Optional[list[str]] = None
        overwrite = bool(body.get("overwrite", False))

        if scope == "single":
            rel_path = body.get("path")
            if not isinstance(rel_path, str) or not rel_path.strip():
                return jsonify({"error": "path is required when scope='single'"}), 400
            target_paths = [rel_path]
            overwrite = True
        elif scope == "all":
            overwrite = True

        try:
            summary = store.auto_annotate(
                detector=active_detector,
                target_paths=target_paths,
                overwrite=overwrite,
                conf_threshold=conf,
                iou_threshold=iou,
                mark_empty=mark_empty,
            )
        except ValueError:
            return jsonify({"error": "Invalid image path"}), 400
        except FileNotFoundError:
            return jsonify({"error": "Image not found"}), 404

        return jsonify(summary)

    return app


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lightweight YOLO bounding-box annotation tool")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory containing images to annotate (default: current directory)",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=None,
        help="Directory where YOLO .txt labels are saved (default: <images-dir>/labels)",
    )
    parser.add_argument(
        "--classes-file",
        type=Path,
        default=None,
        help="Path to classes.txt (default: <images-dir>/classes.txt)",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only scan top-level images-dir instead of subdirectories",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5050, help="Port to listen on (default: 5050)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web browser on startup",
    )
    parser.add_argument(
        "--ncnn-model",
        type=Path,
        default=None,
        help="Path to NCNN model directory (*_ncnn_model) or .param file for startup auto-annotation",
    )
    parser.add_argument(
        "--ncnn-conf",
        type=float,
        default=0.25,
        help="Confidence threshold for NCNN auto-annotation (default: 0.25)",
    )
    parser.add_argument(
        "--ncnn-iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold for NCNN auto-annotation (default: 0.45)",
    )
    parser.add_argument(
        "--ncnn-imgsz",
        type=int,
        default=None,
        help="Input image size for NCNN inference (default: metadata.yaml imgsz or 640)",
    )
    parser.add_argument(
        "--ncnn-classes",
        type=Path,
        default=None,
        help="Optional classes file (.txt or .yaml) for the NCNN model",
    )
    parser.add_argument(
        "--no-auto-annotate",
        action="store_true",
        help="Skip automatic NCNN annotation on startup (still allows running it from the UI)",
    )
    parser.add_argument(
        "--auto-annotate-overwrite",
        action="store_true",
        help="Overwrite existing label files during startup auto-annotation",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    images_dir = args.images_dir.resolve()
    if not images_dir.is_dir():
        print(f"Error: images directory does not exist: {images_dir}")
        return 1

    if not (0.0 < args.ncnn_conf <= 1.0):
        print(f"Error: --ncnn-conf must be in (0.0, 1.0], got {args.ncnn_conf}")
        return 1
    if not (0.0 < args.ncnn_iou <= 1.0):
        print(f"Error: --ncnn-iou must be in (0.0, 1.0], got {args.ncnn_iou}")
        return 1

    store = AnnotationStore(
        images_dir=images_dir,
        labels_dir=args.labels_dir,
        classes_file=args.classes_file,
        recursive=not args.no_recursive,
    )

    explicit_model = args.ncnn_model is not None
    model_path = args.ncnn_model or discover_ncnn_model(
        [images_dir, Path(__file__).resolve().parent]
    )
    detector: Optional[NcnnYoloDetector] = None
    startup_summary: Optional[dict[str, Any]] = None

    if model_path is not None:
        try:
            detector = NcnnYoloDetector(
                model_path=model_path,
                conf_threshold=args.ncnn_conf,
                iou_threshold=args.ncnn_iou,
                imgsz=args.ncnn_imgsz,
                classes_path=args.ncnn_classes,
            )
        except Exception as exc:  # noqa: BLE001
            if explicit_model:
                print(f"Error loading NCNN model '{model_path}': {exc}")
                return 1
            print(f"Warning: skipping auto-discovered NCNN model '{model_path}': {exc}")

    if detector is not None and not args.no_auto_annotate:
        print(
            f"Auto-annotating with NCNN model: {detector.files.param_path} "
            f"(imgsz={detector.imgsz}, conf={detector.conf_threshold})"
        )
        startup_summary = store.auto_annotate(
            detector=detector,
            overwrite=args.auto_annotate_overwrite,
        )
        print(
            f"  Auto-annotate: {startup_summary['annotated']} image(s) labeled "
            f"({startup_summary['total_boxes']} boxes), "
            f"{startup_summary['skipped']} skipped, "
            f"{startup_summary['zero_detections']} with 0 detections "
            f"(no auto-export; edit in UI and export when ready)"
        )
        if startup_summary["errors"]:
            print(f"  Auto-annotate errors: {len(startup_summary['errors'])}")

    app = create_app(store, detector=detector, startup_auto_annotate=startup_summary)

    url = f"http://{args.host}:{args.port}"
    print(f"YOLO Annotator running at {url}")
    print(f"  Images : {store.images_dir} ({len(store.list_images())} found)")
    print(f"  Labels : {store.labels_dir}")
    print(f"  Classes: {store.classes_file} ({len(store.get_classes())} defined)")
    if detector is not None:
        print(f"  NCNN   : {detector.files.param_path}")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
