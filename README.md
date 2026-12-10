# YOLO Annotator

A lightweight, browser-based YOLO bounding-box annotation tool with **UI folder pickers**, **NCNN YOLO auto-annotation**, and one-click **Ultralytics dataset + `.zip` export**.

Everything—selecting your images folder, choosing an NCNN model folder, pre-annotating, editing boxes/labels, and exporting—is done directly inside the web interface.

---

## Features

- **100% UI-Driven Workflow:** Start the app once with no arguments and pick your image and NCNN model folders right in the browser.
- **Interactive Canvas Studio:** Draw, select, move, and resize bounding boxes with zoom-at-cursor, pan, undo/redo (`Ctrl+Z` / `Ctrl+Y`), copy boxes from previous image (`C`), and auto-save.
- **In-App Folder Browser:** Click **Folder...** in the left panel to browse directories, switch image folders on the fly, and toggle recursive subfolder scanning.
- **NCNN YOLO Auto-Annotation:**
  - Click **NCNN Folder...** to browse to any Ultralytics NCNN export folder (`*_ncnn_model` containing `.param`, `.bin`, and `metadata.yaml`; valid folders show an `NCNN` badge).
  - Click **Auto-Annotate** to pre-label unlabeled images, the current image, or all images with adjustable confidence and NMS IoU thresholds.
  - Supports Ultralytics `YOLOv8`, `YOLO11`, and `YOLO26` NCNN exports.
  - **Review before export:** auto-annotation only writes editable `.txt` labels and never auto-exports.
- **Class & Background Management:** Add, rename, filter, or delete classes, click **Load COCO 80** to load standard COCO classes with automatic label remapping, and mark negative images as **Empty BG (`E`)** (unreviewed images are excluded from export by default).
- **Colab-Ready Export & ZIP Download:** Export `images/{train,val}`, `labels/{train,val}`, and `data.yaml` (without a hardcoded local `path:` by default), either by splitting the current dataset or by using a **separate pre-labelled validation folder** (with automatic class-name remapping), then download `yolo_dataset.zip` straight from the browser.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/likhin-maroli/yolo_annotator
cd yolo_annotator
```

### 2. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install flask pillow pyyaml opencv-python numpy ncnn
```

> **Debian / Ubuntu / Raspberry Pi OS (`externally-managed-environment`) tip:**
> If OpenCV, Flask, Pillow, and NumPy are already installed via `apt`, inherit them with `--system-site-packages` so you only install `ncnn` inside `.venv`:
> ```bash
> python3 -m venv --system-site-packages .venv
> .venv/bin/pip install ncnn
> ```

*(For manual annotation only without NCNN auto-annotation, `flask`, `pillow`, and `pyyaml` are enough.)*

---

## Using the App (Web UI Guide)

### 1. Start the server

```bash
.venv/bin/python yolo_annotator.py
```

*(Or `python yolo_annotator.py` if your environment is activated.)*  
Your browser will open automatically at `http://127.0.0.1:5050`.

### 2. Choose your images folder
1. Click **Folder...** in the left **Images** panel (or **Choose Images Folder...** if the current folder has no images).
2. Browse folders (or paste a path and click **Go**), choose whether to **Scan subfolders recursively**, and click **Use This Folder**.

### 3. Choose your NCNN model & auto-annotate (optional)
1. Click **NCNN Folder...** in the top toolbar (or **Choose Folder...** inside **Auto-Annotate**).
2. Navigate to your exported NCNN folder (folders containing `.param` + `.bin` are marked with an `NCNN` badge) and click **Use NCNN Model**.
   - Check **Auto-annotate unlabeled images now** if you want immediate pre-labeling, or run it anytime via **Auto-Annotate** in the toolbar.
3. In the **Auto-Annotate** modal, you can pick the target scope (**Unlabeled images only**, **Current image**, or **All images**) and adjust **Confidence** / **NMS IoU** thresholds.

### 4. Review and fix boxes & labels
- **Draw missed boxes:** Press `W`, pick the class in the right sidebar, and drag on the image.
- **Edit boxes:** Press `V` (or **right-click** a box) to select it, drag inside to move, or drag the 8 square handles to resize.
- **Change class label:** Pick a new class from the box's dropdown in the **Boxes** list (bottom-right) or press keys `1`–`9` while selected.
- **Delete / Empty BG:** Press `Del` to remove a wrong box, or `E` (**Empty BG**) if the image contains no target objects.
- **Auto-save** keeps `.txt` files updated automatically as you edit.

### 5. Export & download `.zip`
1. Click **Export** in the top-right toolbar.
2. Set your output folder name and choose **Validation Set Source**:
   - **Split from current dataset:** Set the **Validation Split Ratio** (e.g. `0.2`) and random seed.
   - **Separate pre-labelled folder:** Click **Browse...** (or paste a path) to pick an existing annotated validation folder (supports both standard YOLO `images/` + `labels/` folders and annotator workspaces, with automatic class-name remapping via `classes.txt` or `data.yaml`). All eligible images in your current workspace go to `train`, and the chosen folder's images/labels go to `val`.
3. Leave **Also export as .zip archive** checked (and **Include local path in data.yaml** unchecked for Google Colab).
4. Click **Export Dataset**, then click **Download ZIP** to save `yolo_dataset.zip`.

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

Upload the downloaded `yolo_dataset.zip` to Colab and run:

```python
!pip install -q ultralytics
!unzip -q /content/yolo_dataset.zip -d /content/

from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(
    data="/content/yolo_dataset/data.yaml",
    epochs=50,
    imgsz=640,
)
```

---

## Project Structure

```text
yolo_annotator/
├── yolo_annotator.py              # Flask server, dataset store, and exporter
├── ncnn_detector.py               # NCNN YOLO inference and output decoding
├── templates/
│   └── index.html                 # HTML5 Canvas UI and folder/export modals
└── tests/
    └── test_ncnn_auto_annotate.py # Unit & API integration tests
```

<details>
<summary>Optional CLI arguments (for headless use or scripting)</summary>

Most settings are configurable in the UI, but startup defaults can also be passed via CLI:

- `--host` / `--port` (default `127.0.0.1:5050`), `--no-browser`
- `--images-dir`, `--labels-dir`, `--classes-file`, `--no-recursive`
- `--ncnn-model`, `--ncnn-conf` (`0.25`), `--ncnn-iou` (`0.45`), `--ncnn-imgsz`, `--ncnn-classes`
- `--no-auto-annotate`, `--auto-annotate-overwrite`

</details>

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
