"""
Fat Cat's Heart - MAIN
======================
Launcher, main window and the code every step shares. Run this file:

    python FatCats_Main.py            (add --no-viewer to start without the 3D tab)

Keep these six files in ONE folder:

    FatCats_Main.py                   this file: window, Setup tab, shared helpers
    FatCats_Step1_Reorganise.py       1  re-organise raw CMRI DICOM
    FatCats_Step2_Segment.py          2  FCN segmentation -> LV_3D_Grid
    FatCats_Step3_Compare.py          3  DICOM vs segmentation, side by side
    FatCats_Step4_Displacement.py     4  Demons displacement
    FatCats_Step5_Viewer.py           5  3D SDF mesh, displacement / strain viewer

Each step module imports its shared pieces from FatCats_Main, so do not rename this file.

Install (Python 3.9+):
    pip install numpy scipy pydicom PyQt5 pyvista pyvistaqt scikit-image
    pip install SimpleITK imageio imageio-ffmpeg opencv-python
    (plus TensorFlow/Keras - only needed for step 2)

Step 2 contains its own FCN model and helpers (needs TensorFlow). Alternatively it can use
CineMA (needs PyTorch and: pip install git+https://github.com/mathpluscode/CineMA ; the weights
download from Hugging Face on first use).
"""

import base64
import importlib
import numpy as np
import sys
import traceback

from pathlib import Path

from PyQt5.QtCore import QObject, QSettings, QThread, Qt, pyqtSignal
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


APP_NAME = "Fat Cat's Heart"


_BASE = r"E:\users\fhe5\Projects\PersonalResearch_Dreams\CardiovascularResearch"


DEFAULTS = {
    "raw_dir": _BASE + r"\Data\PreProcessed_Data",
    "reorg_dir": _BASE + r"\Data\PostProcessed_ByAxis_ByPhase_Data",
    "grid_dir": _BASE + r"\Data\LV_3D_Grid",
    "grid_dir_b": _BASE + r"\Data\LV_3D_Grid_B",
    "outer_weights": _BASE + r"\Software\FaronCode\FCN\weights\lvsc_o.h5",
    "inner_weights": _BASE + r"\Software\FaronCode\FCN\weights\lvsc_i.h5",
    "gpu": "",
}


NPZ_FILENAME = "lv_3d_grid.npz"


DISPLACEMENT_FILENAME = "lv_displacement.npz"


RESULT_KEYS = ("A", "B")  # two segmentation results that can be compared side by side


RESULT_LABELS = {"A": "Result A (main folder)", "B": "Result B (comparison folder)"}


# ============================================================
# SHARED CONTEXT (folders) AND BACKGROUND WORKER
# ============================================================


class Context(QObject):
    """Folder settings shared by every tab; persisted with QSettings."""

    grid_changed = pyqtSignal()  # segmentation / displacement data changed on disk

    def __init__(self):
        super().__init__()
        self.qs = QSettings("FatCat", "FatCatsHeart")
        for key, default in DEFAULTS.items():
            setattr(self, key, str(self.qs.value(key, default)))

    def set(self, key, value):
        setattr(self, key, str(value))
        self.qs.setValue(key, str(value))

    @property
    def grid_path(self):
        return Path(self.grid_dir)

    def result_dir(self, key):
        """Folder of result 'A' (main) or 'B' (second segmentation, for comparison)."""
        if key not in RESULT_KEYS:
            raise ValueError(f"Unknown result: {key!r}")
        return self.grid_dir if key == "A" else self.grid_dir_b


class Cancelled(Exception):
    pass


class Worker(QThread):
    """Runs job(worker) off the GUI thread; job reports through worker.log/progress."""

    log_sig = pyqtSignal(str)
    progress_sig = pyqtSignal(int, int)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = job
        self._cancel = False

    def log(self, message):
        self.log_sig.emit(str(message))

    def progress(self, value, maximum):
        self.progress_sig.emit(int(value), int(max(maximum, 1)))

    def cancel(self):
        self._cancel = True

    def check(self):
        if self._cancel:
            raise Cancelled()

    def run(self):
        try:
            self.succeeded.emit(self.job(self))
        except Cancelled:
            self.failed.emit("__cancelled__")
        except Exception:  # noqa: BLE001
            self.failed.emit(traceback.format_exc())


# ============================================================
# SHARED DICOM METADATA HELPERS (steps 1 and 2)
# ============================================================


def get_float(ds, attribute):
    value = getattr(ds, attribute, None)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def get_vector(ds, name, length):
    value = getattr(ds, name, None)
    if value is None or len(value) != length:
        return None
    return np.asarray(value, dtype=np.float64)


def get_int(ds, attribute, default=0):
    try:
        return int(getattr(ds, attribute, default))
    except (TypeError, ValueError):
        return default


def get_slice_coordinate(ds):
    """Position along the image-plane normal, in mm."""
    position = get_vector(ds, "ImagePositionPatient", 3)
    orientation = get_vector(ds, "ImageOrientationPatient", 6)
    if position is None or orientation is None:
        return None
    normal = np.cross(orientation[:3], orientation[3:])
    norm = np.linalg.norm(normal)
    if norm < 1e-8:
        return None
    return float(np.dot(position, normal / norm))


# ============================================================
# SHARED DATA ACCESS (LV_3D_Grid written by step 2, read by steps 3, 4 and 5)
# ============================================================


def calculate_voxel_spacing(x, y, z):

    spacing = []

    for axis in range(3):

        dx = np.diff(x, axis=axis)
        dy = np.diff(y, axis=axis)
        dz = np.diff(z, axis=axis)

        distances = np.sqrt(
            dx**2 + dy**2 + dz**2
        )

        valid = distances[
            np.isfinite(distances)
            & (distances > 1e-6)
        ]

        if valid.size == 0:

            raise ValueError(
                f"Cannot determine voxel spacing "
                f"for axis {axis}."
            )

        spacing.append(
            float(np.median(valid))
        )

    return tuple(spacing)


def list_phases(grid_dir):
    phases = []
    for folder in Path(grid_dir).glob("Phase_*"):
        if (folder / NPZ_FILENAME).is_file():
            try:
                phases.append(int(folder.name.split("_")[-1]))
            except ValueError:
                continue
    return sorted(phases)


def shared_phases(phases_by_result):
    """Phases to show for several results: the ones every non-empty result has."""
    available = [set(p) for p in phases_by_result.values() if p]
    if not available:
        return []
    return sorted(set.intersection(*available))


def load_phase(grid_dir, phase_index):
    npz_file = Path(grid_dir) / f"Phase_{phase_index:02d}" / NPZ_FILENAME
    if not npz_file.is_file():
        raise FileNotFoundError(npz_file)

    required = ("labels", "outer_mask", "inner_mask",
                "grid_x_mm", "grid_y_mm", "grid_z_mm")
    with np.load(npz_file, allow_pickle=False) as data:
        missing = [k for k in required if k not in data]
        if missing:
            raise KeyError(f"{npz_file} is missing arrays: {missing}")
        labels = data["labels"].copy()
        outer = data["outer_mask"].copy() > 0
        inner = data["inner_mask"].copy() > 0
        x = data["grid_x_mm"].copy()
        y = data["grid_y_mm"].copy()
        z = data["grid_z_mm"].copy()
        trigger = data["trigger_times_ms"].copy() if "trigger_times_ms" in data else None
        slice_pos = data["slice_positions_mm"].copy() if "slice_positions_mm" in data else None
        sources = [str(s) for s in data["source_files"]] if "source_files" in data else []
        model = str(data["segmentation_model"]) if "segmentation_model" in data else ""

    if not (labels.shape == outer.shape == inner.shape == x.shape == y.shape == z.shape):
        raise ValueError("NPZ arrays have incompatible dimensions.")

    return {
        "labels": labels,
        "outer": outer,
        "inner": inner,
        "myocardium": outer & ~inner,
        "x": x, "y": y, "z": z,
        "trigger_times": trigger,
        "slice_positions": slice_pos,
        "source_files": sources,
        "model": model,
    }


def detect_ed_phase(grid_dir, phases):
    """ED = phase with the largest cyclically smoothed LV cavity volume.

    Returns (ed_phase, volumes_mm3, smoothed_mm3). Voxel volume is taken from the
    first phase's coordinate grid (slice geometry is identical across phases)."""
    if not phases:
        raise ValueError("No phases available for end-diastole detection.")

    first = load_phase(grid_dir, phases[0])
    sx, sy, sz = calculate_voxel_spacing(first["x"], first["y"], first["z"])
    voxel_volume = sx * sy * sz

    counts = []
    for phase in phases:
        path = Path(grid_dir) / f"Phase_{phase:02d}" / NPZ_FILENAME
        with np.load(path, allow_pickle=False) as data:
            cavity = data["inner_mask"] > 0 if "inner_mask" in data else data["labels"] == 2
            counts.append(int(np.count_nonzero(cavity)))

    volumes = np.asarray(counts, dtype=np.float64) * voxel_volume
    if not np.any(volumes > 0):
        raise RuntimeError("All LV cavity volumes are zero; check the segmentation.")

    smooth = (
        np.roll(volumes, 2) + 4.0 * np.roll(volumes, 1)
        + 6.0 * volumes + 4.0 * np.roll(volumes, -1)
        + np.roll(volumes, -2)
    ) / 16.0
    return int(phases[int(np.argmax(smooth))]), volumes, smooth


def stored_reference_phase(grid_dir, phases):
    """Reference phase recorded in the displacement files, or None."""
    for phase in phases:
        path = Path(grid_dir) / f"Phase_{phase:02d}" / DISPLACEMENT_FILENAME
        if path.is_file():
            try:
                with np.load(path, allow_pickle=False) as data:
                    if "reference_phase" in data:
                        return int(data["reference_phase"])
            except Exception:  # noqa: BLE001
                continue
    return None


# ============================================================
# GUI HELPERS, SETUP TAB AND GENERIC LONG-RUNNING TASK TAB
# ============================================================


def path_row(line_edit, choose_dir=True, file_filter="All Files (*.*)", on_change=None):
    """Line edit + Browse button in one widget."""
    container = QWidget()
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(line_edit, 1)
    button = QPushButton("Browse...")

    def browse():
        start = line_edit.text() or ""
        if choose_dir:
            chosen = QFileDialog.getExistingDirectory(container, "Select folder", start)
        else:
            chosen, _ = QFileDialog.getOpenFileName(container, "Select file", start, file_filter)
        if chosen:
            line_edit.setText(chosen)
            line_edit.editingFinished.emit()

    button.clicked.connect(browse)
    layout.addWidget(button)
    return container


class SetupTab(QWidget):
    FIELDS = (
        ("raw_dir", "Raw CMRI DICOM folder", True),
        ("reorg_dir", "Re-organised output folder", True),
        ("grid_dir", "Result A folder: LV 3D grid (segmentation + displacement)", True),
        ("grid_dir_b", "Result B folder: second segmentation, for comparison (optional)", True),
        ("outer_weights", "Outer-contour weights (.h5)", False),
        ("inner_weights", "Inner-contour weights (.h5)", False),
    )

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.edits = {}

        layout = QVBoxLayout(self)
        title = QLabel(APP_NAME)
        title.setStyleSheet("font-size: 26px; font-weight: bold;")
        layout.addWidget(title)
        layout.addWidget(QLabel(
            "Cardiac MRI left-ventricle pipeline: re-organise  \u2192  segment  \u2192  compare  "
            "\u2192  displacement  \u2192  3D viewer.\nFolders are saved automatically and "
            "shared by every tab."))

        box = QGroupBox("Folders and model files")
        form = QFormLayout(box)
        for key, label, is_dir in self.FIELDS:
            edit = QLineEdit(getattr(ctx, key))
            edit.editingFinished.connect(lambda k=key: self.commit(k))
            self.edits[key] = edit
            form.addRow(label, path_row(edit, choose_dir=is_dir,
                                        file_filter="Keras weights (*.h5);;All Files (*.*)"))
        self.gpu_edit = QLineEdit(ctx.gpu)
        self.gpu_edit.setPlaceholderText("blank = TensorFlow default (applies before TensorFlow loads)")
        self.gpu_edit.editingFinished.connect(lambda: self.commit("gpu"))
        form.addRow("CUDA device index", self.gpu_edit)
        layout.addWidget(box)

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        refresh = QPushButton("Re-check folders and reload data")
        refresh.clicked.connect(self.recheck)
        layout.addWidget(refresh)
        layout.addStretch()
        self.recheck(emit=False)

    def commit(self, key):
        widget = self.gpu_edit if key == "gpu" else self.edits[key]
        self.ctx.set(key, widget.text().strip())
        if key in ("grid_dir", "grid_dir_b"):
            self.ctx.grid_changed.emit()
        self.recheck(emit=False)

    def recheck(self, emit=True):
        lines = []
        for key, label, is_dir in self.FIELDS:
            path = Path(getattr(self.ctx, key))
            ok = path.is_dir() if is_dir else path.is_file()
            mark = "\u2714" if ok else ("\u2013" if key == "grid_dir_b" else "\u2718")
            lines.append(f"{mark}  {label}")
        for key in RESULT_KEYS:
            folder = Path(self.ctx.result_dir(key))
            phases = list_phases(folder) if folder.is_dir() else []
            lines.append(f"\nSegmented phases found in result {key}: {len(phases)}"
                         + ("  (the folder is created when step 2 saves a result there)"
                            if key == "B" and not folder.is_dir() else ""))
        self.status.setText("\n".join(lines))
        if emit:
            self.ctx.grid_changed.emit()


class TaskTab(QWidget):
    """Settings form + Run/Cancel + progress bar + log. Subclasses build a job."""

    active_tab = None  # only one background task at a time

    def __init__(self, ctx, heading, blurb):
        super().__init__()
        self.ctx = ctx
        self.worker = None

        layout = QVBoxLayout(self)
        head = QLabel(heading)
        head.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(head)
        text = QLabel(blurb)
        text.setWordWrap(True)
        layout.addWidget(text)

        self.form_box = QGroupBox("Settings")
        self.form = QFormLayout(self.form_box)
        layout.addWidget(self.form_box)

        row = QHBoxLayout()
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        row.addWidget(self.run_button)
        row.addWidget(self.cancel_button)
        row.addStretch()
        layout.addLayout(row)

        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        layout.addWidget(self.progress)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setStyleSheet("font-family: Consolas, 'Courier New', monospace;")
        layout.addWidget(self.log_view, 1)

    # ---- to be provided by subclasses ----
    def make_job(self):
        """Return a callable job(worker), or None to abort. May raise to show a message."""
        raise NotImplementedError

    def after_success(self, result):
        pass

    # ---- plumbing ----
    def append_log(self, message):
        self.log_view.appendPlainText(message)

    def start(self):
        if TaskTab.active_tab is not None:
            QMessageBox.information(self, APP_NAME, "Another task is still running.")
            return
        try:
            job = self.make_job()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        if job is None:
            return

        self.append_log("\n--- started ---")
        self.progress.setValue(0)
        self.worker = Worker(job, self)
        self.worker.log_sig.connect(self.append_log)
        self.worker.progress_sig.connect(self._progress)
        self.worker.succeeded.connect(self._succeeded)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._cleanup)
        TaskTab.active_tab = self
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.worker.start()

    def cancel(self):
        if self.worker is not None:
            self.append_log("Cancelling after the current step...")
            self.worker.cancel()

    def _progress(self, value, maximum):
        self.progress.setMaximum(maximum)
        self.progress.setValue(value)

    def _succeeded(self, result):
        self.append_log("--- finished ---")
        try:
            self.after_success(result)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"Post-processing error: {exc}")

    def _failed(self, text):
        if text == "__cancelled__":
            self.append_log("--- cancelled ---")
            return
        self.append_log(text)
        QMessageBox.critical(self, APP_NAME, text.strip().splitlines()[-1])

    def _cleanup(self):
        TaskTab.active_tab = None
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.worker = None


# ============================================================
# APP ICON: a cat holding a heart (embedded, so no image file is needed)
# ============================================================

ICON_PNG_BASE64 = {
    16: (
        "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAMAAAAoLQ9TAAABgFBMVEUZJUUpN2IoM1cZJUXumkb3pU4rOmciLE4A"
        "AAAkMlpbSUoYI0IhLVMpOGQpN2O1czfbY0nokzxEPUylWS3UcWrwR2MAAFUAAIAWIT8XI0IAVVUpOGRJHTxASmhU"
        "VGd1Hj5mRzdyUkWaZz6TZkObioOmfF3JHkDdLU/SOj7ejTzQiknauJjoOljmiE/vlXH3rmjwrJinYCzVW0DRvKnT"
        "wa/xYXbzzqjy0KwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACQyVEkAAAAgHRSTlP///+A//+A/wCA/0mASXb/////////AwJ1"
        "xwPH/////////////////////////////////////wAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAGLfsSoAAAC6SURBVHjaTcjnFoIwDAXgNCS2FqFM"
        "B6Dg3nu9/5tJgR/ec5LcfKBGnt/r4nsjBVku/pJn4Amhsf0iLYQHPuLyoPV8rvVhiehDH3FxIQpDossCsW/BEDPZ"
        "MR3s+fNifn55b2Ego5CPK+LVkcJIDmqYERPfbvWiWQ0OTNfXc5Ikwfm6ntavA4j34J2m6SOW2ABIQ8HpFJCR0AJU"
        "8W673cUVWHDBptxsyqa4MJw0pSiaMxmCUu7Y6TJ2lfoB4iINOOe/Q4kAAAAASUVORK5CYII="
    ),
    32: (
        "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAMAAABEpIrGAAABgFBMVEUaJUYAAAApN2MnM1n5pk3ym0MhLVHslDzV"
        "gzTwRmPlN1f4tXCrZijnjTfYKEoWIT/OeTL4qmj7xIx1eImLWDDLmG1pSjt4UDbaiUHwzLEXIkIYIkEXI0IpOGQp"
        "OGMoN2NRHDxIPkpaREJrVU6bYzSvGjzHaC3SZEbjRVL4mY4YJEQ6MjsoOWZLOz1lZXTvfIz22bwbGy88HDshID80"
        "QGJZJzZTWG2NFDS0ID++NUCyREyjWyOycDO1n43QHkLfMFDbRV3LVS/XU0DQeXfUl4bExMnskW//4bz+6NL/8uQW"
        "Ij8sOl9WYHuAen+CfIC/PzjAQTf1UGzvZ377kaP90J0AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACy6pNYAAAAgHRSTlP+AP7+///////////////+////////////"
        "/yxvmG+Uyv/////////////J/yz//////////////////////////////////////80j////////////AAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAHmSu1MAAAHLSURBVHjahZOHUuMwEIYFlmwFSYd7"
        "CSEhhfRG771fP7j3f5bbtXBiJwP3y6Nd7f+NvbJGZOU/IjgNq7XVJdWqwwzYXP1Amxr40E8JsjJMU2PR04VvAFTT"
        "pWwW/aZMiSoANQPoOmctjIah5xbjdcxqABioOnfoedjwfSl9vxGeUwcAVAY0VK/HOePMsmDica+nGgUgVI82o1RZ"
        "FjyUMvtRhQUg4jEFMYsxCxMa86gA+JwuiPsFQGLt+UVgEC/PGGQGmBhtqLgP4wSd5PDBhWBD2UwB0Ai/4Ho7Fwhc"
        "7HgI8BE670AEzTE6/SEgMPEzoRCsaA7sN2PoH4Zwk+SvwL0wFjf3NUBMYowDVwhq0afpZDJ9gkQINxgbJkkBkNGC"
        "5h3VubsPgvu7jgIazgYdDXz3vMBx2Enp9fr09Lq0dsIcJ/C8wxmA75Dq15+3SUnrt5KGrs8AYp61O11tdzvtM5Ms"
        "AiGcgd1dA3Xhr1nREiBhZ+oWgVsFqVwCRtJu31whcHXTtuVgDvSzJgYHx19SHR8Mshb6AFTITFvb6G9vzSsVAMok"
        "T1xe5n1SxouzkSvsHh3t5pYb+urlib29oq8vb7nylawvjn6lPLvdn+kfTA8qI6cdIOoAAAAASUVORK5CYII="
    ),
    64: (
        "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAMAAACdt4HsAAABgFBMVEUaJUYAAAApN2P6pkwlMlohLlPzlzv1nULy"
        "RmTXKEqnWhXLdijmOFjZhjQWID/9+/hySTD/47+0YxvmjDX817D4tnOQEiyPVST6yJOYVRz65tIbGy/9mqzJaxyO"
        "Div6y6opN2NSOTVwdIioJjW4aiNPRU1sFDH5qGcYJEMpOGTNHUFGPEixJ0LKaC3+sFb5vYErOGPQNlHGSjPrZYHq"
        "18YZI0IrKj1QGDaHSyavGDcYJEMqN2EpN2NOWHSHjqGzOzG0RCu3WCGoqrW9vcPEVjDNfWbLyczv6eUWIT9cQz7G"
        "GTv5VXHxjZP90J4aGk0WIT8WIT8XI0YXIkIXIkAAMzMcOXEyHTwpNmMrOmY4QFw5RWZFTmxlbYaaIzeMjJaYna6m"
        "cUWzhFzWS0XAY2fYgEnZm4zGt67SxbzkSVb6nmn+npT9qrj4tKj+uMUWIz+Tk5z8j6EAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADZhYrkAAAAgHRSTlP+AP7//v////////////7/////////////"
        "/////////8z/////////xbX///////8s/////y//////kBaL///////////////T//////8Kd7wWSLcFCf9Qd///"
        "/////////////////////////1H//wAAAAAAAAAAAAAAAAAAAM1Nr50AAARRSURBVHjatZf3e6JKFIZnBcXM3AmI"
        "CAL2EmOJmsT0Tdn0tr333su9//9P9zBUXdAke+/HQ3DOnO/lnCH4OOjaHwr9h4D+k2YpdgGVmk/6IYB+M3YJNfsj"
        "gI3rsUvq+kYQsFGKXVqlDR/w8Ap+IDz0AM3YldR0AY9jV9RjBxBoQOInmXgp0IQN6AdmMa6P99cxDtyjzwCBJ9jG"
        "FI8rgpcgoR14lgzQDPI5QdbbUf62LgtcsMYmA5R4no/Z54nMcRyxivBj3gm3JzAt1/1YiQF4X1INMrgE1tjoRJI0"
        "kCSdsKGGE9ZsTQoYfgPALXINSMKShrFMCMnn4Y+M8aqEAd7IQYETAblvApUxoel8otslpNtN5BOUYJkK33KTABqB"
        "m+QOcI1axeYpBwCuS/Ncl+NoDR/koDyijQHolPt6XoOlZspDPcQ68/ZYkGvnXwWqjwFgKnxgS81kGS1A3o/gDwLF"
        "4wBpgtNuNkddAPVDmKTHAubsR+UIWhEEdvGUwGQsAFNugigeA2j7/UeL4HYkQJLdLEUUjYxvyhiiqLgDWYoEeA1k"
        "RfFIFH0AG2a9JkYAcd45ytg1GOIuv+c5gFevHIqGO8Rl1+EA4BM7JeLfsb68e+gD9szK335FRIq7HgfgSKM+YNk0"
        "X/mAV6a57AOo5lmGAf7/kCHWTXOv5w57e6ZZ91tI43AAjxOCo6xYMU2Dc4ecYZoVMesOE5iPqsBNEZSjw0HDGwmN"
        "weFR0RtFVRCHV2lYjawCymZGwjQcsFl5QxJBCUoqVQSlUjeFoQnyprIZBKA4O55tfRooxV6Dc/03wb8IsggetNEr"
        "KoNPW89sjwNwxWMhk1UMQ+lZuVwK9GNx8Yd1ZdSeNQcNYd6zDAOQznrgMhnrkrGMqYMDdrEjGcYhOooClOE5wJtj"
        "Aea2q2rn/Ufl7Vvl4/uOWt2egwqAwMEzaIcDKluvdz8PDEUpZjPpaqE6Pz/fUV+urr5UO/ARAulMtqgoxuDz7uut"
        "Shjgxebzp7rM1qpaTZ6df//nLFlV1U7S1lqVTcna0+ebLyrhLcA66nIa6leTZz9/5nJgm5pKulKhi7Ss88H83wAo"
        "bhF2Osnc9+SoOjuWP47GA1B8FZOd7XdfRu1f3m3vELw67A8DIKTVCCVz+8P+/TkI1rTR3DCAbn8r0Bt/BXTDCWqT"
        "Ad7XElnw/QteUJoI0Nx3Or3vA/a9oHaBCtx3bqgCN1i+wBrYyWR4DZygfoFFRBL8NJHxwtSQFlhQushTQGi5XC6r"
        "UyNSIbg8mjnLALMoRDOFEf9KWJYNWEeTCepMaNI6AyyhCELLtbci/GjJ/rE9G0VYm2pZx1ohwj/r/Fq/Fz6NVgpr"
        "rVbrdK2wgiILsDcc6xEJj1T19FRVH0VMr3s7lgcRTaDpmUJU+dDAA3/TdTcqCa2sRE7dDW77bt1Hl9T9WyMbz3uz"
        "l7Ef/wrZ+i7dvnOMpqenJ53Hd24v/T+b76vpX8kFjTOgANHCAAAAAElFTkSuQmCC"
    ),
    256: (
        "iVBORw0KGgoAAAANSUhEUgAAAQAAAAEACAMAAABrrFhUAAABgFBMVEXfnpPdbWgYGk8VIj2xXVPNkmwoKT0WIT4Q"
        "Q1ClMyijTBfWbDLvaIIWIT6GjaBAQID90Z4mNF5YYn2gMUO9gUvY2+EnNV4aJUYAAAAoN2P6pkwlMluoWhT0lzoh"
        "LVP2nUL0R2X++/jYKErmN1eNDiv+4r4WIT/IahwbGy/+sFf+nK/xU3Pt6+vMdynnizS1ZBrPHUFtRzDsQF790tX6"
        "xpHYhTOUFC371rCWUxr85s/bMlDLGj5RQkeNUiarFzb4tnJGPEm4aiX5qGpROzf2m5kpOGSDTSUXI0J6PRK3UyMp"
        "JjpzEy/2zKc0HTwpOGQpOGRNGTdbQju0SC+qrLaKTB0YI0MsN2QpNmLISDbKaiqcorK3JkMpOGStIjyysrm1t8HE"
        "xs0YI0MXI0K6cS0VI0IXJEMpOGP4tq0YI0PwpY5VWm+VJS6aZTyTk53yhpIAAIB5eofapo9oaHXaR0nU1tz2eI36"
        "nnBlboZ5gZaOlafSgXf4vYP+u8f/ydM8R2dBTGpiHtqUAAAAgHRSTlP//wok///mowb/////XP8E/9T/////uP4A"
        "/v/+//////////////7////////////////////////////////////////N/9H///////+sLf//////rxVL////"
        "/2v/////Y43/Fy2L/0f///////8C/////////////////////z4hxjwAABQGSURBVHja7Z2JX9NIG8cLgtfq3u8b"
        "egZQ1lckzUbaUpAKiC0UWXg55BJPVrzeRV2PXV11//U3xySZmUySmUkmhC5PPhWEzmR+33meZ44kJdP3D7fMMYBj"
        "AMcAjgEcAzgGcAyAwTaWd/eXms1sqqzZXNrfXd4QDmB5dymbalvaXRYGIPXiuSBQA1jeb2aPjDX3l2MGsLyUPWK2"
        "tBwjgM1m9ghaczMmAMtHUr6JYDkGABtL2SNsSxsRAXyzmz3itvtNFAAbzeyRt+YGP4DNbEfYJieA7v1sh9j+aR4A"
        "Rzv7Ybmwmx1AJ4Q/lAhOswLoLP0BqdAHwHK242yZBUB3s/MANLvpAZzuQP1+eYAE4JulbEfa0jeUAPazHWr7dAA2"
        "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"
    ),
}


def make_app_icon():
    """QIcon built from the embedded PNGs (16, 32, 64 and 256 px)."""
    icon = QIcon()
    for _size, encoded in sorted(ICON_PNG_BASE64.items()):
        pixmap = QPixmap()
        if pixmap.loadFromData(base64.b64decode(encoded), "PNG"):
            icon.addPixmap(pixmap)
    return icon


# ============================================================
# MAIN WINDOW AND ENTRY POINT
# ============================================================


class MainWindow(QMainWindow):

    # (tab title, module, class). Modules are imported here, not at the top of this file,
    # because every step module imports shared code back from FatCats_Main.
    STEP_TABS = (
        ("1  Re-organise", "FatCats_Step1_Reorganise", "ReorganiseTab"),
        ("2  Segment", "FatCats_Step2_Segment", "SegmentTab"),
        ("3  Compare", "FatCats_Step3_Compare", "CompareTab"),
        ("4  Displacement", "FatCats_Step4_Displacement", "DisplacementTab"),
        ("5  3D Viewer", "FatCats_Step5_Viewer", "ViewerTab"),
    )

    def __init__(self, use_viewer=True):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(make_app_icon())
        self.resize(1500, 950)

        self.ctx = Context()
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.viewer = None

        self.tabs.addTab(SetupTab(self.ctx), "Setup")
        for title, module_name, class_name in self.STEP_TABS:
            if class_name == "ViewerTab" and not use_viewer:
                continue
            try:
                module = importlib.import_module(module_name)
                tab = getattr(module, class_name)(self.ctx)
            except Exception:  # noqa: BLE001  (one broken step must not blank the app)
                problem = traceback.format_exc()
                print(problem, file=sys.stderr, flush=True)
                tab = QPlainTextEdit(f"{title.strip()} could not be loaded.\n\n{problem}")
                tab.setReadOnly(True)
            if class_name == "ViewerTab":
                self.viewer = tab if hasattr(tab, "shutdown") else None
            self.tabs.addTab(tab, title)

    def closeEvent(self, event):
        active = TaskTab.active_tab
        if active is not None and active.worker is not None:
            if QMessageBox.question(
                    self, APP_NAME,
                    "A task is still running. Cancel it and quit?") != QMessageBox.Yes:
                event.ignore()
                return
            active.worker.cancel()
            active.worker.wait(10000)
        if self.viewer is not None:
            self.viewer.shutdown()
        event.accept()


def install_excepthook():
    """Show uncaught exceptions instead of failing silently (PyQt would otherwise hide them)."""
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        print(text, file=sys.stderr, flush=True)
        try:
            QMessageBox.critical(None, APP_NAME, text[-1800:])
        except Exception:  # noqa: BLE001
            pass
    sys.excepthook = hook


def main():
    install_excepthook()
    if sys.platform == "win32":
        # Own taskbar identity, so Windows shows the cat icon instead of the Python icon.
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FatCat.FatCatsHeart")
        except Exception:  # noqa: BLE001
            pass
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(make_app_icon())  # also used by dialogs
    print("Building window...", flush=True)
    window = MainWindow(use_viewer="--no-viewer" not in sys.argv)
    window.show()
    window.raise_()
    window.activateWindow()
    print("Window shown.", flush=True)
    sys.exit(app.exec_())


if __name__ == "__main__":
    # The step modules do `from FatCats_Main import ...`. When this file is run as a script it is
    # called "__main__", so register it under its real name; otherwise Python would load a second copy.
    sys.modules.setdefault("FatCats_Main", sys.modules["__main__"])
    main()
