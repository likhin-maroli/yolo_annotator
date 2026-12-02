"""NCNN YOLO inference helpers for automatic pre-annotation.

Supports Ultralytics NCNN export directories (containing ``*.param``,
``*.bin``, and optional ``metadata.yaml``) as well as explicit ``.param``/``.bin``
model files. Handles both standard anchor-free YOLO outputs ``(4 + nc, N)``
with NMS and end-to-end post-NMS outputs ``(N, 6)`` (e.g. YOLO26).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Iterable, Optional

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class Detection:
    """Single normalized bounding-box detection."""

    class_id: int
    confidence: float
    xc: float
    yc: float
    w: float
    h: float
    class_name: Optional[str] = None

    def to_box_payload(self, target_class_id: Optional[int] = None) -> dict[str, Any]:
        """Convert to AnnotationStore bounding-box payload."""
        return {
            "class_id": self.class_id if target_class_id is None else target_class_id,
            "xc": self.xc,
            "yc": self.yc,
            "w": self.w,
            "h": self.h,
        }


@dataclass(frozen=True)
class NcnnModelFiles:
    """Resolved file paths and metadata for an NCNN model."""

    param_path: Path
    bin_path: Path
    metadata_path: Optional[Path]
    class_names: list[str]
    imgsz: Optional[int]
    end2end: Optional[bool]


def _load_classes_file(classes_path: Path) -> list[str]:
    """Load class names from a plain .txt or YAML file."""
    if not classes_path.is_file():
        raise FileNotFoundError(f"Classes file not found: {classes_path}")
    if classes_path.suffix.lower() in {".yaml", ".yml"}:
        loaded = yaml.safe_load(classes_path.read_text(encoding="utf-8")) or {}
        return _parse_names_field(loaded.get("names"))
    lines = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def _parse_names_field(raw_names: Any) -> list[str]:
    """Parse Ultralytics metadata.yaml ``names`` (dict or list) into ordered list."""
    if isinstance(raw_names, list):
        return [str(item).strip() for item in raw_names if str(item).strip()]
    if isinstance(raw_names, dict):
        items: list[tuple[int, str]] = []
        for k, v in raw_names.items():
            try:
                idx = int(k)
            except (TypeError, ValueError):
                continue
            items.append((idx, str(v).strip()))
        items.sort(key=lambda pair: pair[0])
        if not items:
            return []
        max_idx = items[-1][0]
        ordered = [f"class_{i}" for i in range(max_idx + 1)]
        for idx, name in items:
            if idx >= 0 and name:
                ordered[idx] = name
        return ordered
    return []


def _parse_imgsz_field(raw_imgsz: Any) -> Optional[int]:
    if isinstance(raw_imgsz, int) and raw_imgsz > 0:
        return raw_imgsz
    if isinstance(raw_imgsz, (list, tuple)) and raw_imgsz:
        try:
            val = int(raw_imgsz[0])
            return val if val > 0 else None
        except (TypeError, ValueError):
            return None
    return None


def resolve_ncnn_model_files(
    model_path: Path,
    classes_path: Optional[Path] = None,
) -> NcnnModelFiles:
    """Resolve ``.param``, ``.bin``, and optional metadata from a path."""
    target = model_path.expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"NCNN model path does not exist: {target}")

    metadata_path: Optional[Path] = None
    if target.is_dir():
        param_candidates = sorted(target.glob("*.ncnn.param")) or sorted(target.glob("*.param"))
        if not param_candidates:
            raise FileNotFoundError(f"No .param file found inside NCNN directory: {target}")
        param_path = param_candidates[0]

        bin_candidates = [
            param_path.with_suffix(".bin"),
            target / param_path.name.replace(".param", ".bin"),
        ]
        bin_path = next((p for p in bin_candidates if p.is_file()), None)
        if bin_path is None:
            fallback_bins = sorted(target.glob("*.ncnn.bin")) or sorted(target.glob("*.bin"))
            if not fallback_bins:
                raise FileNotFoundError(f"No .bin file found inside NCNN directory: {target}")
            bin_path = fallback_bins[0]

        meta_candidate = target / "metadata.yaml"
        if meta_candidate.is_file():
            metadata_path = meta_candidate
    else:
        if target.suffix.lower() == ".bin":
            param_candidate = target.with_suffix(".param")
            if not param_candidate.is_file():
                raise FileNotFoundError(f"Matching .param file not found for {target}")
            param_path = param_candidate
            bin_path = target
        elif target.suffix.lower() == ".param":
            param_path = target
            bin_candidate = target.with_suffix(".bin")
            if not bin_candidate.is_file():
                raise FileNotFoundError(f"Matching .bin file not found for {target}")
            bin_path = bin_candidate
        else:
            raise ValueError(f"Expected NCNN model directory or .param/.bin file, got: {target}")

        meta_candidate = param_path.parent / "metadata.yaml"
        if meta_candidate.is_file():
            metadata_path = meta_candidate

    class_names: list[str] = []
    imgsz: Optional[int] = None
    end2end: Optional[bool] = None

    if metadata_path is not None:
        meta = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
        if isinstance(meta, dict):
            class_names = _parse_names_field(meta.get("names"))
            imgsz = _parse_imgsz_field(meta.get("imgsz"))
            if "end2end" in meta:
                end2end = bool(meta["end2end"])

    if classes_path is not None:
        class_names = _load_classes_file(classes_path.expanduser().resolve())

    return NcnnModelFiles(
        param_path=param_path,
        bin_path=bin_path,
        metadata_path=metadata_path,
        class_names=class_names,
        imgsz=imgsz,
        end2end=end2end,
    )


def discover_ncnn_model(search_dirs: Iterable[Path]) -> Optional[Path]:
    """Find a default NCNN model directory if one exists in the workspace."""
    seen: set[Path] = set()
    for base in search_dirs:
        resolved = base.resolve()
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)

        explicit = resolved / "ncnn_model"
        if explicit.is_dir() and (list(explicit.glob("*.param"))):
            return explicit

        candidates = sorted(
            p for p in resolved.iterdir()
            if p.is_dir()
            and (p.name.endswith("_ncnn_model") or "ncnn" in p.name.lower())
            and list(p.glob("*.param"))
            and list(p.glob("*.bin"))
        )
        if candidates:
            return candidates[0]
    return None


def _parse_param_blobs(param_path: Path) -> tuple[str, str]:
    """Extract input and final output blob names from an NCNN .param file."""
    input_blob = "in0"
    last_output_blob = "out0"
    lines = param_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for line in lines[2:]:
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        layer_type = parts[0]
        try:
            in_count = int(parts[2])
            out_count = int(parts[3])
        except ValueError:
            continue
        blob_start = 4
        if layer_type == "Input" and out_count >= 1 and len(parts) > blob_start + in_count:
            input_blob = parts[blob_start + in_count]
        if out_count >= 1 and len(parts) >= blob_start + in_count + out_count:
            last_output_blob = parts[blob_start + in_count]
    return input_blob, last_output_blob


def letterbox(
    image_bgr: np.ndarray,
    new_shape: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize and pad image to square ``new_shape`` while preserving aspect ratio."""
    orig_h, orig_w = image_bgr.shape[:2]
    gain = min(new_shape / orig_w, new_shape / orig_h)
    unpad_w = int(round(orig_w * gain))
    unpad_h = int(round(orig_h * gain))

    dw = (new_shape - unpad_w) / 2.0
    dh = (new_shape - unpad_h) / 2.0

    if (orig_w, orig_h) != (unpad_w, unpad_h):
        interp = cv2.INTER_AREA if gain < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image_bgr, (unpad_w, unpad_h), interpolation=interp)
    else:
        resized = image_bgr

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, gain, (left, top)


def _xyxy_to_normalized_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    orig_w: int,
    orig_h: int,
    gain: float,
    pad_left: int,
    pad_top: int,
) -> Optional[tuple[float, float, float, float]]:
    """Map letterboxed xyxy coordinates back to clamped normalized (xc, yc, w, h)."""
    ox1 = max(0.0, min(float(orig_w), (x1 - pad_left) / gain))
    oy1 = max(0.0, min(float(orig_h), (y1 - pad_top) / gain))
    ox2 = max(0.0, min(float(orig_w), (x2 - pad_left) / gain))
    oy2 = max(0.0, min(float(orig_h), (y2 - pad_top) / gain))
    bw = ox2 - ox1
    bh = oy2 - oy1
    if bw <= 1.0 or bh <= 1.0 or orig_w <= 0 or orig_h <= 0:
        return None
    return (
        ((ox1 + ox2) / 2.0) / orig_w,
        ((oy1 + oy2) / 2.0) / orig_h,
        bw / orig_w,
        bh / orig_h,
    )


def _is_end2end_output(
    arr: np.ndarray,
    num_classes: Optional[int],
    end2end_hint: Optional[bool],
) -> bool:
    """Heuristically detect post-NMS (N, 6) output vs standard (4+nc, N)."""
    if end2end_hint is True:
        return True
    if end2end_hint is False:
        return False
    if arr.ndim != 2:
        return False

    rows, cols = arr.shape
    if cols == 6 and rows != 6:
        if num_classes is not None and rows == 4 + num_classes and cols > 100:
            return False
        # Typical end2end output has <= 300 rows and 6 cols: [x1, y1, x2, y2, conf, cls_id]
        if rows <= 1000:
            cls_vals = arr[:, 5]
            confs = arr[:, 4]
            looks_like_ids = np.all(np.abs(cls_vals - np.round(cls_vals)) < 1e-3)
            looks_like_confs = np.all((confs >= -0.01) & (confs <= 1.01))
            if looks_like_ids and looks_like_confs:
                return True
    return False


def decode_yolo_output(
    raw_output: np.ndarray,
    orig_size: tuple[int, int],
    input_size: int,
    gain: float,
    pad: tuple[int, int],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    class_names: Optional[list[str]] = None,
    end2end_hint: Optional[bool] = None,
) -> list[Detection]:
    """Decode raw NCNN YOLO output tensor into normalized detections."""
    arr = np.asarray(raw_output, dtype=np.float32)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return []

    orig_w, orig_h = orig_size
    pad_left, pad_top = pad
    names = class_names or []
    num_classes = len(names) if names else None

    if _is_end2end_output(arr, num_classes=num_classes, end2end_hint=end2end_hint):
        if arr.shape[1] != 6 and arr.shape[0] == 6:
            arr = arr.T
        detections: list[Detection] = []
        max_coord = float(np.max(arr[:, :4])) if len(arr) else 0.0
        coord_scale = float(input_size) if max_coord <= 2.0 else 1.0
        for row in arr:
            conf = float(row[4])
            if conf < conf_threshold:
                continue
            cls_id = int(round(float(row[5])))
            if cls_id < 0:
                continue
            norm = _xyxy_to_normalized_box(
                float(row[0]) * coord_scale,
                float(row[1]) * coord_scale,
                float(row[2]) * coord_scale,
                float(row[3]) * coord_scale,
                orig_w,
                orig_h,
                gain,
                pad_left,
                pad_top,
            )
            if norm is None:
                continue
            cname = names[cls_id] if cls_id < len(names) else None
            detections.append(
                Detection(
                    class_id=cls_id,
                    confidence=conf,
                    xc=norm[0],
                    yc=norm[1],
                    w=norm[2],
                    h=norm[3],
                    class_name=cname,
                )
            )
        return detections

    # Orient predictions to shape (num_candidates, channels)
    if num_classes is not None:
        if arr.shape[0] in (4 + num_classes, 5 + num_classes) and arr.shape[1] not in (
            4 + num_classes,
            5 + num_classes,
        ):
            preds = arr.T
        else:
            preds = arr
    elif arr.shape[0] < arr.shape[1]:
        preds = arr.T
    else:
        preds = arr

    channels = preds.shape[1]
    if channels < 5:
        return []

    has_objectness = num_classes is not None and channels == 5 + num_classes
    coord_max = float(np.max(preds[:, :4])) if len(preds) else 0.0
    coord_scale = float(input_size) if coord_max <= 2.0 else 1.0

    if has_objectness:
        obj = preds[:, 4:5]
        class_scores = preds[:, 5:] * obj
    else:
        class_scores = preds[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    confs = class_scores[np.arange(len(preds)), class_ids]
    keep = confs >= conf_threshold
    if not np.any(keep):
        return []

    preds = preds[keep]
    class_ids = class_ids[keep]
    confs = confs[keep]

    cx = preds[:, 0] * coord_scale
    cy = preds[:, 1] * coord_scale
    bw = preds[:, 2] * coord_scale
    bh = preds[:, 3] * coord_scale
    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0

    # Per-class offset trick so cv2.dnn.NMSBoxes runs class-aware NMS in one call.
    offset = class_ids.astype(np.float32) * float(input_size * 2)
    nms_boxes = np.stack([x1 + offset, y1 + offset, bw, bh], axis=1).tolist()
    indices = cv2.dnn.NMSBoxes(
        nms_boxes,
        confs.tolist(),
        float(conf_threshold),
        float(iou_threshold),
    )
    if len(indices) == 0:
        return []

    flat_indices = np.asarray(indices).reshape(-1).tolist()
    detections = []
    for idx in flat_indices:
        cls_id = int(class_ids[idx])
        conf = float(confs[idx])
        bx1 = float(x1[idx])
        by1 = float(y1[idx])
        bx2 = bx1 + float(bw[idx])
        by2 = by1 + float(bh[idx])
        norm = _xyxy_to_normalized_box(
            bx1, by1, bx2, by2, orig_w, orig_h, gain, pad_left, pad_top
        )
        if norm is None:
            continue
        cname = names[cls_id] if cls_id < len(names) else None
        detections.append(
            Detection(
                class_id=cls_id,
                confidence=conf,
                xc=norm[0],
                yc=norm[1],
                w=norm[2],
                h=norm[3],
                class_name=cname,
            )
        )
    return detections


def _import_ncnn_module() -> Any:
    """Import ``ncnn``, falling back to a local ``.venv`` site-packages if present."""
    try:
        import ncnn as imported_ncnn  # type: ignore[import-not-found]

        return imported_ncnn
    except ImportError:
        py_tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
        local_site = Path(__file__).resolve().parent / ".venv" / "lib" / py_tag / "site-packages"
        if local_site.is_dir() and str(local_site) not in sys.path:
            sys.path.append(str(local_site))
            try:
                import ncnn as imported_ncnn  # type: ignore[import-not-found]

                return imported_ncnn
            except ImportError:
                pass
        raise RuntimeError(
            "Python package 'ncnn' is required for NCNN auto-annotation. "
            "Run with .venv/bin/python or install it with: .venv/bin/pip install ncnn"
        )


class NcnnYoloDetector:
    """Runs YOLO object detection on an NCNN ``.param``/``.bin`` model."""

    def __init__(
        self,
        model_path: Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: Optional[int] = None,
        classes_path: Optional[Path] = None,
        ncnn_module: Any = None,
    ) -> None:
        if ncnn_module is None:
            ncnn_module = _import_ncnn_module()

        self._ncnn = ncnn_module
        self.files = resolve_ncnn_model_files(model_path, classes_path=classes_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz or self.files.imgsz or 640)

        self._net = self._ncnn.Net()
        self._net.opt.use_vulkan_compute = False
        self._net.load_param(str(self.files.param_path))
        self._net.load_model(str(self.files.bin_path))

        in_names = list(self._net.input_names()) if hasattr(self._net, "input_names") else []
        out_names = list(self._net.output_names()) if hasattr(self._net, "output_names") else []
        parsed_in, parsed_out = _parse_param_blobs(self.files.param_path)
        self.input_name = in_names[0] if in_names else parsed_in
        self.output_name = out_names[-1] if out_names else parsed_out

    def predict(
        self,
        image_path: Path,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> list[Detection]:
        """Run NCNN inference on a single image file."""
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Failed to read image for inference: {image_path}")

        orig_h, orig_w = image_bgr.shape[:2]
        padded, gain, pad = letterbox(image_bgr, new_shape=self.imgsz)

        pixel_bgr2rgb = getattr(self._ncnn.Mat, "PIXEL_BGR2RGB", None)
        if pixel_bgr2rgb is None:
            pixel_bgr2rgb = self._ncnn.Mat.PixelType.PIXEL_BGR2RGB
        mat_in = self._ncnn.Mat.from_pixels(
            padded,
            pixel_bgr2rgb,
            padded.shape[1],
            padded.shape[0],
        )
        mat_in.substract_mean_normalize([0.0, 0.0, 0.0], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])

        extractor = self._net.create_extractor()
        extractor.input(self.input_name, mat_in)
        ret, mat_out = extractor.extract(self.output_name)
        if ret != 0:
            raise RuntimeError(f"NCNN extraction failed (code {ret}) for {image_path.name}")

        raw = np.array(mat_out, copy=True)
        return decode_yolo_output(
            raw_output=raw,
            orig_size=(orig_w, orig_h),
            input_size=self.imgsz,
            gain=gain,
            pad=pad,
            conf_threshold=self.conf_threshold if conf_threshold is None else float(conf_threshold),
            iou_threshold=self.iou_threshold if iou_threshold is None else float(iou_threshold),
            class_names=self.files.class_names,
            end2end_hint=self.files.end2end,
        )
