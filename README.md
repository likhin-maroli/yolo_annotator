# YOLO Annotator

A lightweight, fast, browser-based YOLO bounding-box annotation studio with **NCNN YOLO auto-annotation** and one-click **Ultralytics dataset + `.zip` export**. Built with Python (Flask) and an HTML5 Canvas UI.

---

## Features

- **Fast Browser Canvas Studio:** Draw, select, move, and resize bounding boxes smoothly with zoom-at-cursor, pan, undo/redo (`Ctrl+Z` / `Ctrl+Y`), copy boxes from previous image (`C`), and auto-save.
- **Built-in Folder Picker:** Browse and switch image folders directly from the web UI (`Folder...`), with recursive or top-level scanning for `.png`, `.jpg`, `.jpeg`, `.bmp`, and `.webp` images.
- **NCNN YOLO Auto-Annotation:**
  - Automatically pre-annotates unlabeled images on startup when an NCNN model (`*_ncnn_model` or `ncnn_model`) is present or passed via `--ncnn-model`.
  - Switch NCNN model folders (`NCNN Folder...`) and run or re-run inference on unlabeled, current, or all images (`Auto-Annotate`) with adjustable confidence and NMS IoU thresholds.
  - Supports Ultralytics NCNN exports (`YOLOv8`, `YOLO11`, `YOLO26` end-to-end and standard anchor-free/anchor-based outputs) and reads `metadata.yaml` for class names and `imgsz`.
  - **Safe by default:** skips already-labeled images on startup and **never auto-exports**, so you can review, edit boxes/labels, and export manually when ready.
- **Class Management:** Add, rename, or safely delete classes (with automatic label ID shifting), filter large class lists, or click **Load COCO 80** to load standard COCO classes and remap matching labels.
- **Background (Negative) Image Support:** Mark images with no objects as **Empty BG (`E`)** to export empty `.txt` label files while keeping unreviewed (`Unlabeled`) images excluded by default.
- **Colab-Ready Export & ZIP Download:** Generates `images/{train,val}`, `labels/{train,val}`, and `data.yaml` (omitting hardcoded local `path:` by default for portability to Google Colab/Kaggle), with optional `.zip` archive creation and direct browser download.

---

## Project Structure

```text
yolo_annotator/
├── yolo_annotator.py              # Flask server, AnnotationStore, CLI, and dataset exporter
├── ncnn_detector.py               # NCNN YOLO inference, letterbox preprocessing, NMS/decoding
├── templates/
│   └── index.html                 # Single-file HTML5 Canvas annotation UI
└── tests/
    └── test_ncnn_auto_annotate.py # Unit & API integration tests
```

---

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd yolo_annotator
```

### 2. Install Python dependencies

Create a virtual environment and install the required packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install flask pillow pyyaml opencv-python numpy ncnn
```

> **Debian / Ubuntu / Raspberry Pi OS (`externally-managed-environment`) tip:**
> If OpenCV, Flask, Pillow, or NumPy are already installed via `apt`, inherit them with `--system-site-packages` so you only need to install `ncnn` inside `.venv`:
> ```bash
> python3 -m venv --system-site-packages .venv
> .venv/bin/pip install ncnn
> ```

*(If you only want manual annotation without NCNN auto-annotation, `flask`, `pillow`, and `pyyaml` are sufficient.)*

---

## Quick Start

1. **Run the annotator** inside a folder containing images (or pass `--images-dir`):

   ```bash
   python yolo_annotator.py --images-dir /path/to/images
   ```

   Or using the virtual environment:

   ```bash
   .venv/bin/python yolo_annotator.py
   ```

2. **Open in browser:** By default the app starts at `http://127.0.0.1:5050` and opens automatically (disable with `--no-browser`, or change port with `--port 5051`).

3. **Auto-annotate with NCNN (optional):**
   - Place an Ultralytics-exported NCNN folder (e.g. `best_ncnn_model/` containing `model.ncnn.param`, `model.ncnn.bin`, and `metadata.yaml`) inside the project or images directory for automatic discovery, **or** pass `--ncnn-model /path/to/best_ncnn_model`, **or** pick it in the UI via **NCNN Folder...**.
   - Startup auto-annotation labels unlabeled images and saves `.txt` files into `labels/` without exporting.

4. **Review & edit in the UI:**
   - Fix boxes/labels on the canvas, mark negative samples with `E` (**Empty BG**), and let **Auto-save** persist `.txt` label files.

5. **Export for training:**
   - Click **Export**, configure validation split ratio (default `0.2`), keep **Also export as .zip archive** checked for Colab/remote training, click **Export Dataset**, and click **Download ZIP**.

---

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--images-dir` | Current working directory | Root folder to scan for images |
| `--labels-dir` | `<images-dir>/labels` | Directory where YOLO `.txt` label files are stored |
| `--classes-file` | `<images-dir>/classes.txt` | Path to `classes.txt` |
| `--no-recursive` | `False` | Only scan top-level `--images-dir` instead of subdirectories |
| `--host` | `127.0.0.1` | Host interface to bind |
| `--port` | `5050` | Port to listen on |
| `--no-browser` | `False` | Do not open the browser automatically on startup |
| `--ncnn-model` | Auto-discovered | Path to `*_ncnn_model` directory or `.param` file |
| `--ncnn-conf` | `0.25` | Confidence threshold for NCNN detections |
| `--ncnn-iou` | `0.45` | NMS IoU threshold for NCNN detections |
| `--ncnn-imgsz` | `metadata.yaml` or `640` | Inference input image size |
| `--ncnn-classes` | `None` | Optional `.txt` or `.yaml` class names file for the NCNN model |
| `--no-auto-annotate` | `False` | Skip startup auto-annotation (still usable from the UI) |
| `--auto-annotate-overwrite` | `False` | Overwrite existing label files during startup auto-annotation |

---

## Keyboard & Mouse Shortcuts

| Shortcut | Action |
|---|---|
| `W` | Draw bounding box mode |
| `V` | Select / Move / Resize mode |
| `A` / `←` | Previous image |
| `D` / `→` | Next image |
| `1` – `9` | Select active class (or reassign selected box in Select mode) |
| `C` | Copy boxes from previous image |
| `E` | Mark image as Empty Background |
| `Tab` | Cycle through boxes on current image |
| `Del` / `Backspace` | Delete selected box |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+S` | Save annotations now |
| `F` / `0` | Fit image to viewport |
| `H` | Toggle box label overlays |
| `Mouse Wheel` | Zoom at cursor |
| `Space` + Drag / Middle-Drag | Pan canvas |
| Right-click on box | Quickly select box under cursor |

---

## Training in Google Colab

1. Export your dataset as `yolo_dataset.zip` from the **Export** modal (leave **Include local path in data.yaml** unchecked).
2. Upload and unzip `yolo_dataset.zip` in Colab:

   ```python
   !pip install -q ultralytics
   !unzip -q /content/yolo_dataset.zip -d /content/

   from ultralytics import YOLO

   model = YOLO("yolo11n.pt")
   model.train(
       data="/content/yolo_dataset/data.yaml",
       epochs=50,
       imgsz=640,
   )
   ```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
