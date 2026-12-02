"""Tests for NCNN YOLO auto-annotation and manual edit/export workflow."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import yaml

import ncnn_detector
import yolo_annotator


class _FakeMat:
    PIXEL_BGR2RGB = 1

    def __init__(self, data: np.ndarray) -> None:
        self._data = np.asarray(data, dtype=np.float32)

    @classmethod
    def from_pixels(cls, img: np.ndarray, pixel_type: int, w: int, h: int) -> "_FakeMat":
        assert img.shape[1] == w and img.shape[0] == h
        return cls(img.astype(np.float32))

    def substract_mean_normalize(self, mean: list[float], norm: list[float]) -> None:
        self._norm_called = (mean, norm)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return self._data.astype(dtype) if dtype is not None else self._data


class _FakeNcnnFactory:
    """Builds a minimal fake `ncnn` module returning a predetermined tensor."""

    def __init__(self, output_tensor: np.ndarray) -> None:
        self.output_tensor = output_tensor
        self.PIXEL_BGR2RGB = 1
        self.Mat = _FakeMat

    def Net(self) -> "_FakeNet":  # noqa: N802
        return _FakeNet(self.output_tensor)


class _FakeNet:
    def __init__(self, output_tensor: np.ndarray) -> None:
        self._output_tensor = output_tensor
        self.opt = SimpleNamespace(use_vulkan_compute=True)
        self.loaded_param: str = ""
        self.loaded_model: str = ""

    def load_param(self, path: str) -> int:
        self.loaded_param = path
        return 0

    def load_model(self, path: str) -> int:
        self.loaded_model = path
        return 0

    def input_names(self) -> list[str]:
        return ["in0"]

    def output_names(self) -> list[str]:
        return ["out0"]

    def create_extractor(self) -> "_FakeExtractor":
        return _FakeExtractor(self._output_tensor)


class _FakeExtractor:
    def __init__(self, output_tensor: np.ndarray) -> None:
        self._output_tensor = output_tensor

    def input(self, name: str, mat: _FakeMat) -> None:
        assert name == "in0"
        assert getattr(mat, "_norm_called", None) == ([0.0, 0.0, 0.0], [1.0 / 255.0] * 3)

    def extract(self, name: str) -> tuple[int, _FakeMat]:
        assert name == "out0"
        return 0, _FakeMat(self._output_tensor)


def _create_sample_ncnn_dir(
    root: Path,
    names: dict[int, str],
    imgsz: int = 640,
    end2end: bool | None = None,
) -> Path:
    model_dir = root / "best_ncnn_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.ncnn.param").write_text(
        "7767517\n2 2\nInput in0 0 1 in0\nSplit out0 1 1 in0 out0\n",
        encoding="utf-8",
    )
    (model_dir / "model.ncnn.bin").write_bytes(b"\x00\x01\x02\x03")
    meta: dict[str, object] = {"imgsz": [imgsz, imgsz], "names": names}
    if end2end is not None:
        meta["end2end"] = end2end
    (model_dir / "metadata.yaml").write_text(
        yaml.safe_dump(meta, sort_keys=False),
        encoding="utf-8",
    )
    return model_dir


def _write_test_image(path: Path, width: int = 800, height: int = 400) -> None:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (40, 120, 200)
    assert cv2.imwrite(str(path), img)


class NcnnAutoAnnotateTests(unittest.TestCase):
    def test_resolve_and_discover_ncnn_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = _create_sample_ncnn_dir(root, {0: "cat", 1: "dog"}, imgsz=320, end2end=True)

            discovered = ncnn_detector.discover_ncnn_model([root])
            self.assertEqual(discovered, model_dir.resolve())

            files = ncnn_detector.resolve_ncnn_model_files(model_dir)
            self.assertEqual(files.param_path, (model_dir / "model.ncnn.param").resolve())
            self.assertEqual(files.bin_path, (model_dir / "model.ncnn.bin").resolve())
            self.assertEqual(files.class_names, ["cat", "dog"])
            self.assertEqual(files.imgsz, 320)
            self.assertTrue(files.end2end)

    def test_decode_standard_yolo_output_with_letterbox_and_nms(self) -> None:
        # Original 800x400 image letterboxed to 640x640 -> gain=0.8, pad=(0, 160).
        img = np.zeros((400, 800, 3), dtype=np.uint8)
        _, gain, pad = ncnn_detector.letterbox(img, new_shape=640)
        self.assertAlmostEqual(gain, 0.8)
        self.assertEqual(pad, (0, 160))

        # Two overlapping cat predictions (class 0) + one low-conf background row.
        # Box in padded coords: cx=320, cy=320, w=160, h=160 -> orig center=(0.5, 0.5), w=0.25, h=0.5
        raw = np.zeros((6, 3), dtype=np.float32)
        raw[:, 0] = [320.0, 320.0, 160.0, 160.0, 0.90, 0.05]
        raw[:, 1] = [324.0, 322.0, 158.0, 158.0, 0.70, 0.05]  # overlaps heavily, should be suppressed by NMS
        raw[:, 2] = [100.0, 200.0, 40.0, 40.0, 0.10, 0.10]   # below conf threshold

        dets = ncnn_detector.decode_yolo_output(
            raw_output=raw,
            orig_size=(800, 400),
            input_size=640,
            gain=gain,
            pad=pad,
            conf_threshold=0.25,
            iou_threshold=0.45,
            class_names=["cat", "dog"],
            end2end_hint=False,
        )
        self.assertEqual(len(dets), 1)
        det = dets[0]
        self.assertEqual(det.class_id, 0)
        self.assertEqual(det.class_name, "cat")
        self.assertAlmostEqual(det.xc, 0.5, places=3)
        self.assertAlmostEqual(det.yc, 0.5, places=3)
        self.assertAlmostEqual(det.w, 0.25, places=3)
        self.assertAlmostEqual(det.h, 0.5, places=3)

    def test_decode_end2end_yolo26_output(self) -> None:
        # 800x400 -> 640x640 letterbox: pad=(0, 160), gain=0.8.
        # Padded box [160, 240, 480, 400] -> orig [200, 100, 600, 300] -> xc=0.5, yc=0.5, w=0.5, h=0.5
        raw = np.zeros((1, 300, 6), dtype=np.float32)
        raw[0, 0] = [160.0, 240.0, 480.0, 400.0, 0.88, 15.0]
        names = [f"coco_{i}" for i in range(80)]
        names[15] = "cat"

        dets = ncnn_detector.decode_yolo_output(
            raw_output=raw,
            orig_size=(800, 400),
            input_size=640,
            gain=0.8,
            pad=(0, 160),
            conf_threshold=0.25,
            class_names=names,
            end2end_hint=True,
        )
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].class_id, 15)
        self.assertEqual(dets[0].class_name, "cat")
        self.assertAlmostEqual(dets[0].xc, 0.5, places=3)
        self.assertAlmostEqual(dets[0].yc, 0.5, places=3)
        self.assertAlmostEqual(dets[0].w, 0.5, places=3)
        self.assertAlmostEqual(dets[0].h, 0.5, places=3)

    def test_startup_auto_annotate_edit_and_manual_export_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir = root / "workspace"
            images_dir.mkdir()
            _write_test_image(images_dir / "img1.png", 800, 400)
            _write_test_image(images_dir / "img2.png", 800, 400)

            # Pre-existing manual label on img2 should be preserved on startup.
            labels_dir = images_dir / "labels"
            labels_dir.mkdir()
            (labels_dir / "img2.txt").write_text("0 0.200000 0.200000 0.100000 0.100000\n", encoding="utf-8")
            (images_dir / "classes.txt").write_text("cat\n", encoding="utf-8")

            coco_names = {i: f"coco_{i}" for i in range(80)}
            coco_names[15] = "cat"
            model_dir = _create_sample_ncnn_dir(root, coco_names, imgsz=640, end2end=True)

            # Fake NCNN returns class_id 15 ("cat") -> should map to existing class 0 ("cat")!
            raw = np.zeros((1, 300, 6), dtype=np.float32)
            raw[0, 0] = [160.0, 240.0, 480.0, 400.0, 0.91, 15.0]
            fake_ncnn = _FakeNcnnFactory(raw)

            detector = ncnn_detector.NcnnYoloDetector(model_path=model_dir, ncnn_module=fake_ncnn)
            store = yolo_annotator.AnnotationStore(images_dir=images_dir)

            summary = store.auto_annotate(detector, overwrite=False)
            self.assertEqual(summary["annotated"], 1)
            self.assertEqual(summary["skipped"], 1)
            self.assertEqual(summary["total_boxes"], 1)
            # Must NOT auto-export yolo_dataset!
            self.assertFalse((images_dir / "yolo_dataset").exists())

            # Mapped class_id 15 ("cat") -> 0 ("cat") in classes.txt
            ann1 = store.get_annotations("img1.png")
            self.assertEqual(ann1["status"], "labeled")
            self.assertEqual(len(ann1["boxes"]), 1)
            self.assertEqual(ann1["boxes"][0]["class_id"], 0)

            # Pre-existing img2.txt was untouched
            ann2 = store.get_annotations("img2.png")
            self.assertAlmostEqual(ann2["boxes"][0]["xc"], 0.2, places=3)

            # Simulate UI edit + manual export via Flask endpoints
            app = yolo_annotator.create_app(store, detector=detector, startup_auto_annotate=summary)
            client = app.test_client()

            info_res = client.get("/api/info").get_json()
            self.assertTrue(info_res["ncnn"]["configured"])
            self.assertEqual(info_res["ncnn"]["startup_summary"]["annotated"], 1)

            # User adds class "kitten" and edits img1's box coordinates & label
            add_cls = client.post("/api/classes", json={"name": "kitten"})
            self.assertEqual(add_cls.status_code, 201)

            edit_res = client.put(
                "/api/annotations/img1.png",
                json={
                    "boxes": [{"class_id": 1, "xc": 0.45, "yc": 0.55, "w": 0.30, "h": 0.40}],
                    "mark_empty": False,
                },
            )
            self.assertEqual(edit_res.status_code, 200)
            self.assertEqual(edit_res.get_json()["box_count"], 1)

            # Verify UI template renders cleanly
            index_res = client.get("/")
            self.assertEqual(index_res.status_code, 200)
            self.assertIn(b"Auto-Annotate", index_res.data)

            # Verify re-annotating single image from UI works
            re_res = client.post("/api/auto-annotate", json={"scope": "single", "path": "img2.png"})
            self.assertEqual(re_res.status_code, 200)
            self.assertEqual(re_res.get_json()["annotated"], 1)

            # Verify /api/auto-annotate returns 400 when no detector is configured
            no_det_client = yolo_annotator.create_app(store).test_client()
            no_det_res = no_det_client.post("/api/auto-annotate", json={"scope": "unlabeled"})
            self.assertEqual(no_det_res.status_code, 400)

            # Now user explicitly triggers Export
            export_res = client.post("/api/export", json={"output_dir": "yolo_dataset", "val_ratio": 0.5})
            self.assertEqual(export_res.status_code, 200)
            payload = export_res.get_json()
            self.assertEqual(payload["train_count"] + payload["val_count"], 2)
            self.assertTrue(Path(payload["yaml_path"]).is_file())

    def test_main_runs_startup_auto_annotate_and_no_auto_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_test_image(root / "photo.png", 640, 640)
            model_dir = _create_sample_ncnn_dir(root, {0: "cat"}, imgsz=640, end2end=True)

            raw = np.zeros((1, 10, 6), dtype=np.float32)
            raw[0, 0] = [100.0, 100.0, 300.0, 300.0, 0.85, 0.0]

            class _FakeDetector(ncnn_detector.NcnnYoloDetector):
                def __init__(self, *args, **kwargs) -> None:
                    kwargs["ncnn_module"] = _FakeNcnnFactory(raw)
                    super().__init__(*args, **kwargs)

            with patch.object(yolo_annotator, "NcnnYoloDetector", _FakeDetector):
                with patch.object(yolo_annotator.Flask, "run", return_value=None) as mock_run:
                    rc = yolo_annotator.main(
                        [
                            "--images-dir",
                            str(root),
                            "--ncnn-model",
                            str(model_dir),
                            "--no-browser",
                        ]
                    )
                    self.assertEqual(rc, 0)
                    mock_run.assert_called_once()

            self.assertTrue((root / "labels" / "photo.txt").is_file())
            self.assertEqual((root / "classes.txt").read_text(encoding="utf-8").strip(), "cat")
            self.assertFalse((root / "yolo_dataset").exists())

    def test_folder_browser_and_switch_images_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a = root / "folder_a"
            dir_b = root / "folder_b"
            nested = dir_b / "nested"
            dir_a.mkdir()
            nested.mkdir(parents=True)
            _write_test_image(dir_a / "a1.png", 640, 640)
            _write_test_image(dir_b / "b1.png", 640, 640)
            _write_test_image(nested / "b2.png", 640, 640)

            model_dir = _create_sample_ncnn_dir(root, {0: "cat"}, imgsz=640, end2end=True)
            raw = np.zeros((1, 10, 6), dtype=np.float32)
            raw[0, 0] = [100.0, 100.0, 300.0, 300.0, 0.90, 0.0]
            detector = ncnn_detector.NcnnYoloDetector(model_path=model_dir, ncnn_module=_FakeNcnnFactory(raw))

            store = yolo_annotator.AnnotationStore(images_dir=dir_a)
            app = yolo_annotator.create_app(store, detector=detector)
            client = app.test_client()

            # UI includes folder picker button and modal
            html = client.get("/").data
            self.assertIn(b"btnChooseFolder", html)
            self.assertIn(b"folderModal", html)

            # Browse root folder
            browse_res = client.get(f"/api/folders?path={root}")
            self.assertEqual(browse_res.status_code, 200)
            browse_data = browse_res.get_json()
            names = [f["name"] for f in browse_data["folders"]]
            self.assertIn("folder_a", names)
            self.assertIn("folder_b", names)

            # Switch to folder_b with recursive=True and auto_annotate=True
            sw_res = client.post(
                "/api/images-dir",
                json={"path": str(dir_b), "recursive": True, "auto_annotate": True},
            )
            self.assertEqual(sw_res.status_code, 200)
            sw_data = sw_res.get_json()
            self.assertEqual(Path(sw_data["images_dir"]), dir_b.resolve())
            self.assertEqual(len(sw_data["images"]), 2)
            self.assertEqual(sw_data["auto_annotate"]["annotated"], 2)
            self.assertTrue((dir_b / "labels" / "b1.txt").is_file())
            self.assertTrue((dir_b / "labels" / "nested" / "b2.txt").is_file())
            self.assertFalse((dir_b / "yolo_dataset").exists())

            # Switch with recursive=False sees only top-level image b1.png
            sw_top = client.post(
                "/api/images-dir",
                json={"path": str(dir_b), "recursive": False, "auto_annotate": False},
            )
            self.assertEqual(sw_top.status_code, 200)
            self.assertEqual([img["path"] for img in sw_top.get_json()["images"]], ["b1.png"])

            # Missing folder returns 404
            bad_res = client.post("/api/images-dir", json={"path": str(root / "missing")})
            self.assertEqual(bad_res.status_code, 404)


if __name__ == "__main__":
    unittest.main()
