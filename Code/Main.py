"""
Fat Cat's Heart - MAIN
======================
Launcher, main window and the code every step shares. Run this file:

    python Main.py            (add --no-viewer to start without the 3D tab)

Keep these six files in ONE folder:

    Main.py                   this file: window, Setup tab, shared helpers
    Reorganise.py             re-organise raw CMRI DICOM
    Segment.py                FCN / CineMA / PULSE segmentation -> LV_3D_Grid
    Displacement.py           polar mapping / feature tracking displacement (LV)
    2DViewer.py               2D Viewer: DICOM vs segmentation, side by side
    3DViewer.py               3D Viewer: SDF mesh, displacement / strain

Each of the other modules imports its shared pieces from Main, so do not rename this file.

Install (Python 3.9+):
    pip install numpy scipy pydicom PyQt5 pyvista pyvistaqt scikit-image
    pip install SimpleITK imageio imageio-ffmpeg opencv-python
    (plus TensorFlow/Keras - only needed for Segment)

Slots: the app holds up to two datasets, slot A and slot B. Each has its own results folder and
optionally its own images, so the slots can be two models on one patient (slot-B image folders blank)
or two different patients. Set names and folders on the Setup tab.

The Segment module contains its own FCN model and helpers (needs TensorFlow). Alternatively it can use
PULSE (needs PyTorch and: pip install transformers ; weights folder set on the Setup tab).
CineMA (needs PyTorch and: pip install git+https://github.com/mathpluscode/CineMA ; the weights
download from Hugging Face on first use).
"""

import os

# switch the oneDNN notice (and its small numerical differences) off before TensorFlow is loaded
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # 0 = all, 1 = hide INFO, 2 = also hide WARNING, 3 = also hide ERROR

import base64
import importlib
import numpy as np
import re
import sys
import traceback

from pathlib import Path

from scipy.ndimage import binary_dilation, label as label_regions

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
    "name_a": "Result A",
    "name_b": "Result B",
    "raw_dir_b": "",    # patient B is independent of patient A: its own folders
    "reorg_dir_b": "",
    "outer_weights": _BASE + r"\Software\FaronCode\FCN\weights\lvsc_o.h5",
    "inner_weights": _BASE + r"\Software\FaronCode\FCN\weights\lvsc_i.h5",
    "rv_outer_weights": _BASE + r"\Software\FaronCode\FCN\weights\rvsc_o.h5",
    "rv_inner_weights": _BASE + r"\Software\FaronCode\FCN\weights\rvsc_i.h5",
    "pulse_weights": _BASE + r"\Software\PULSE\checkpoints\folds_vdino",
    "gpu": "",
}


NPZ_FILENAME = "lv_3d_grid.npz"


RV_NPZ_FILENAME = "rv_3d_grid.npz"  # right-ventricle masks of the same phase and slices (optional)


DISPLACEMENT_FILENAME = "lv_displacement.npz"
RV_DISPLACEMENT_FILENAME = "rv_displacement.npz"  # same kind of file for the right ventricle


RESULT_KEYS = ("A", "B")  # two segmentation results that can be compared side by side


RESULT_LABELS = {"A": "Result A (main folder)", "B": "Result B (comparison folder)"}


# The two slots. Each slot has its own result folder and, optionally, its own images, so the
# slots hold two models on ONE patient (type the same image folders for both) or TWO patients.
# These helpers accept any object with the Context attributes and fall back to slot A.


HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def check_h5_file(path):
    """'' when `path` looks like a usable Keras .h5 weights file, else a short reason."""
    path = Path(str(path).strip())
    if not path.is_file():
        return "file not found"
    if path.suffix.lower() not in (".h5", ".hdf5"):
        return "not an .h5 file"
    try:
        if path.stat().st_size == 0:
            return "file is empty"
        with open(path, "rb") as handle:
            for offset in (0, 512, 1024, 2048):  # the HDF5 signature may follow a user block
                handle.seek(offset)
                if handle.read(8) == HDF5_SIGNATURE:
                    return ""
    except OSError as error:
        return f"cannot be read ({error})"
    return "not a valid HDF5 file (wrong header)"


def pulse_fold_number(text):
    """Fold number in a checkpoint path such as 'fold_0/best_model.pth', 'Fold0', 'fold-3.pth' or
    '2/best_model.pth' (case and separator do not matter); None when there is none."""
    text = str(text).replace("\\", "/")
    match = re.search(r"fold[\s_\-]*(\d+)", text, re.I)
    if match:
        return int(match.group(1))
    for part in text.split("/"):  # a folder or file named just by its number
        stem = part.rsplit(".", 1)[0]
        if stem.isdigit():
            return int(stem)
    return None


def pulse_checkpoint_files(path):
    """Checkpoint files of a PULSE weights folder, found exactly as Segment loads them."""
    path = Path(path)
    return (sorted(path.glob("fold_*/best_model.pth")) or sorted(path.glob("fold_*.pth"))
            or sorted(path.glob("*/best_model.pth")) or sorted(path.glob("*.pth")))


def check_pulse_weights(path):
    """(problem, folds): problem is '' when the PULSE weights can be loaded; folds lists the
    fold numbers that could be read from the file or folder names (may be empty)."""
    path = Path(str(path).strip())
    if not path.exists():
        return "folder not found", []
    if path.is_file():
        return ("" if path.suffix.lower() == ".pth" and path.stat().st_size else
                "not a .pth checkpoint"), []
    found = pulse_checkpoint_files(path)
    if not found:
        return ("no .pth checkpoints found (expected fold_0/best_model.pth ... fold_4/best_model.pth "
                "inside the selected folder)"), []
    empty = [p.parent.name or p.name for p in found if p.stat().st_size == 0]
    folds = sorted({n for n in (pulse_fold_number(p.relative_to(path).as_posix()) for p in found)
                    if n is not None})
    if empty:
        return f"empty checkpoint file in {', '.join(empty)}", folds
    return "", folds

def pulse_weights_info(path):
    """What the PULSE weights path on the Setup tab holds:
    {"kind": "none" | "single" | "multi", "folds": [...], "fold": int | None, "count": int}.
    multi = a weights folder with several checkpoints (the folds); single = one checkpoint
    (a .pth file, or a folder such as .../fold_2 holding one)."""
    info = {"kind": "none", "folds": [], "fold": None, "count": 0}
    text = str(path or "").strip()
    if not text or check_pulse_weights(text)[0]:
        return info
    path = Path(text)
    files = [path] if path.is_file() else pulse_checkpoint_files(path)
    info["count"] = len(files)
    if len(files) == 1:
        info["kind"] = "single"
        holder = path if path.is_dir() else files[0]
        for name in (path.name, path.parent.name, files[0].stem):  # fold_2 folder / fold_2.pth file
            number = pulse_fold_number(name)
            if number is not None:
                info["fold"] = number
                break
    else:
        info["kind"] = "multi"
        info["folds"] = check_pulse_weights(text)[1]
    return info


def slot_name(ctx, key):
    """Display name of a slot, set on the Setup tab."""
    return (str(getattr(ctx, "name_" + key.lower(), "") or "").strip()) or f"Result {key}"


def slot_raw(ctx, key):
    """Raw DICOM folder of a slot (each patient has its own; slot B never falls back to A)."""
    return str(getattr(ctx, "raw_dir_b" if key == "B" else "raw_dir", "") or "").strip()


def slot_reorg(ctx, key):
    """Re-organised output folder of a slot (each patient has its own; slot B never falls back to A)."""
    return str(getattr(ctx, "reorg_dir_b" if key == "B" else "reorg_dir", "") or "").strip()


def _same_folder(a, b):
    import os
    return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def same_patient(ctx):
    """True when both slots read the same images (so they hold two segmentations of one patient)."""
    return _same_folder(slot_raw(ctx, "A"), slot_raw(ctx, "B"))


# ============================================================
# SHARED CONTEXT (folders) AND BACKGROUND WORKER
# ============================================================


class Context(QObject):
    """Folder settings shared by every tab; persisted with QSettings."""

    grid_changed = pyqtSignal()  # segmentation / displacement data changed on disk
    fields_changed = pyqtSignal()  # any Setup-tab field was edited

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
# SHARED DICOM METADATA HELPERS (Re-Organise and Segment)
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
# SHARED DATA ACCESS (LV_3D_Grid written by Segment, read by the viewers and Displacement)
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


def _phases_with(grid_dir, filenames):
    phases = []
    for folder in Path(grid_dir).glob("Phase_*"):
        if any((folder / name).is_file() for name in filenames):
            try:
                phases.append(int(folder.name.split("_")[-1]) - 1)   # folders count from 1
            except ValueError:
                continue
    return sorted(phases)


def list_phases(grid_dir):
    """Phases that have a left-ventricle and/or a right-ventricle result (each is independent)."""
    return _phases_with(grid_dir, (NPZ_FILENAME, RV_NPZ_FILENAME))


def list_lv_phases(grid_dir):
    """Phases that have a left-ventricle result."""
    return _phases_with(grid_dir, (NPZ_FILENAME,))


def shared_phases(phases_by_result):
    """Phases to show for several results: the ones every non-empty result has."""
    available = [set(p) for p in phases_by_result.values() if p]
    if not available:
        return []
    return sorted(set.intersection(*available))


STRAY_BRIDGE_PX = 3  # slices whose masks lie within this many pixels count as the same structure


def split_lv_and_stray(labels, outer, inner, bridge_px=STRAY_BRIDGE_PX):
    """Separate the LV from masks that belong to something else (RV, liver, noise ...).

    The LV is the largest structure: masks are grouped per slice (8-connected), and masks on
    neighbouring slices are joined when they lie within `bridge_px` pixels of each other, which
    tolerates small shifts between breath-holds. Everything outside the largest group is 'stray'.
    Returns (outer_lv, inner_lv, stray) as boolean (z, y, x) volumes."""
    outer = np.asarray(outer) > 0
    inner = np.asarray(inner) > 0
    base = outer | inner | (np.asarray(labels) > 0)
    if not base.any():
        return outer, inner, np.zeros_like(base)

    structure = np.ones((3, 3), dtype=bool)
    per_slice, offset = [], 0
    for plane in base:
        regions, count = label_regions(plane, structure=structure)
        regions = np.where(regions > 0, regions + offset, 0)
        per_slice.append(regions)
        offset += count
    if offset <= 1:
        return outer, inner, np.zeros_like(base)

    parent = list(range(offset + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k in range(len(per_slice) - 1):
        for region in np.unique(per_slice[k]):
            if region == 0:
                continue
            grown = binary_dilation(per_slice[k] == region, structure=structure,
                                    iterations=max(int(bridge_px), 1))
            for other in np.unique(per_slice[k + 1][grown]):
                if other > 0:
                    parent[find(int(region))] = find(int(other))

    stack = np.stack(per_slice, axis=0)
    roots = np.array([find(i) for i in range(offset + 1)])
    group = roots[stack]
    group[stack == 0] = 0
    sizes = np.bincount(group[group > 0])
    keep = group == int(np.argmax(sizes))
    return outer & keep, inner & keep, base & ~keep


def list_rv_phases(grid_dir):
    """Phases of a result folder that have a right-ventricle file."""
    return _phases_with(grid_dir, (RV_NPZ_FILENAME,))


def load_rv_phase(grid_dir, phase_index, shape):
    """Right-ventricle masks of one phase, or None when Segment has not segmented the RV (or the
    file belongs to a different slice stack than the LV grid). RV labels: 1 wall, 2 cavity."""
    rv_file = Path(grid_dir) / f"Phase_{phase_index + 1:02d}" / RV_NPZ_FILENAME
    if not rv_file.is_file():
        return None
    try:
        with np.load(rv_file, allow_pickle=False) as data:
            outer = data["rv_outer_mask"].copy() > 0
            inner = data["rv_inner_mask"].copy() > 0
            model = str(data["segmentation_model"]) if "segmentation_model" in data else ""
    except (KeyError, ValueError, OSError):
        return None
    if (shape is not None and outer.shape != tuple(shape)) or inner.shape != outer.shape:
        return None
    # keep one connected structure, like the LV (small stray detections elsewhere are dropped)
    labels = (outer & ~inner).astype(np.uint8) + 2 * inner.astype(np.uint8)
    outer, inner, stray = split_lv_and_stray(labels, outer, inner)
    labels = np.where(stray, 0, labels).astype(np.uint8)
    return {"labels": labels, "outer": outer, "inner": inner, "wall": outer & ~inner,
            "model": model}


def _load_rv_only_phase(grid_dir, phase_index):
    """Phase data for a result that has only the right ventricle: an empty LV on the RV's grid."""
    rv_file = Path(grid_dir) / f"Phase_{phase_index + 1:02d}" / RV_NPZ_FILENAME
    if not rv_file.is_file():
        return None
    with np.load(rv_file, allow_pickle=False) as data:
        x, y, z = (data[k].copy() for k in ("grid_x_mm", "grid_y_mm", "grid_z_mm"))
        trigger = data["trigger_times_ms"].copy() if "trigger_times_ms" in data else None
        slice_pos = data["slice_positions_mm"].copy() if "slice_positions_mm" in data else None
        sources = [str(f) for f in data["source_files"]] if "source_files" in data else []
    rv = load_rv_phase(grid_dir, phase_index, None)
    if rv is None:
        raise ValueError(f"{rv_file} could not be read.")
    empty = np.zeros(x.shape, dtype=bool)
    return {"has_lv": False, "rv": rv, "labels": np.zeros(x.shape, dtype=np.uint8), "stray": empty,
            "outer": empty, "inner": empty, "myocardium": empty,
            "x": x, "y": y, "z": z, "trigger_times": trigger, "slice_positions": slice_pos,
            "source_files": sources, "model": rv["model"]}


def load_phase(grid_dir, phase_index, remove_stray=True):
    npz_file = Path(grid_dir) / f"Phase_{phase_index + 1:02d}" / NPZ_FILENAME
    if not npz_file.is_file():
        rv_only = _load_rv_only_phase(grid_dir, phase_index)
        if rv_only is None:
            raise FileNotFoundError(npz_file)
        return rv_only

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

    if remove_stray:
        outer, inner, stray = split_lv_and_stray(labels, outer, inner)
        labels = np.where(stray, 0, labels).astype(labels.dtype)
    else:
        stray = np.zeros(outer.shape, dtype=bool)

    rv = load_rv_phase(grid_dir, phase_index, labels.shape)

    return {
        "has_lv": True,    # False for a result that holds only the right ventricle
        "rv": rv,          # right ventricle {"labels", "outer", "inner", "wall", "model"} or None
        "labels": labels,  # LV only (1 myocardium, 2 cavity); stray masks are in "stray"
        "stray": stray,    # masks that are not part of the LV, shown in the 2D Viewer but never meshed
        "outer": outer,
        "inner": inner,
        "myocardium": outer & ~inner,
        "x": x, "y": y, "z": z,
        "trigger_times": trigger,
        "slice_positions": slice_pos,
        "source_files": sources,
        "model": model,
    }


def cavity_volumes(grid_dir, phases):
    """LV cavity volume (mm^3) of every phase, stray masks excluded.

    The voxel volume is taken from the first phase's coordinate grid (slice geometry is identical
    across the phases of one scan)."""
    if not phases:
        raise ValueError("No phases available.")
    first = load_phase(grid_dir, phases[0])
    sx, sy, sz = calculate_voxel_spacing(first["x"], first["y"], first["z"])
    voxel_volume = sx * sy * sz

    counts = []
    for phase in phases:
        path = Path(grid_dir) / f"Phase_{phase + 1:02d}" / NPZ_FILENAME
        if not path.is_file():  # right-ventricle-only phase: no LV cavity
            counts.append(0)
            continue
        with np.load(path, allow_pickle=False) as data:
            labels = data["labels"]
            outer = data["outer_mask"] if "outer_mask" in data else labels > 0
            inner = data["inner_mask"] if "inner_mask" in data else labels == 2
            counts.append(int(np.count_nonzero(split_lv_and_stray(labels, outer, inner)[1])))
    return np.asarray(counts, dtype=np.float64) * voxel_volume


def smooth_cyclic(volumes):
    """Binomial smoothing that wraps around (the cardiac cycle is periodic)."""
    volumes = np.asarray(volumes, dtype=np.float64)
    return (
        np.roll(volumes, 2) + 4.0 * np.roll(volumes, 1)
        + 6.0 * volumes + 4.0 * np.roll(volumes, -1)
        + np.roll(volumes, -2)
    ) / 16.0


def detect_ed_phase(grid_dir, phases):
    """ED = phase with the largest cyclically smoothed LV cavity volume.

    Returns (ed_phase, volumes_mm3, smoothed_mm3)."""
    if not phases:
        raise ValueError("No phases available for end-diastole detection.")
    volumes = cavity_volumes(grid_dir, phases)
    if not np.any(volumes > 0):
        raise RuntimeError("All LV cavity volumes are zero; check the segmentation.")
    smooth = smooth_cyclic(volumes)
    return int(phases[int(np.argmax(smooth))]), volumes, smooth


# ============================================================
# MATCHING CARDIAC PHASES BETWEEN TWO PATIENTS
# ============================================================

PHASE_MATCH_MODES = (
    ("landmarks", "ED / ES landmarks (recommended)"),
    ("time", "Trigger time (ms)"),
    ("number", "Phase number"),
)


def cycle_positions(volumes):
    """Position of every phase in the cardiac cycle from the cavity-volume curve.

    0 = end diastole (largest volume), 1 = end systole (smallest), 2 = back at ED (exclusive):
    systole (ED -> ES) and diastole (ES -> ED) are each stretched to length 1, so patients with
    different heart rates or phase counts line up. Returns (positions, ed_index, es_index);
    indices are positions in the phase list. A flat or empty curve falls back to even spacing."""
    volumes = np.asarray(volumes, dtype=np.float64)
    n = len(volumes)
    even = np.arange(n) * 2.0 / max(n, 1)
    if n < 3 or not np.any(volumes > 0):
        return even, 0, 0
    smooth = smooth_cyclic(volumes)
    ed, es = int(np.argmax(smooth)), int(np.argmin(smooth))
    systole = (es - ed) % n
    if systole == 0:
        return even, ed, es
    diastole = n - systole
    positions = np.empty(n)
    for i in range(n):
        d = (i - ed) % n
        positions[i] = d / systole if d <= systole else 1.0 + (d - systole) / diastole
    return positions, ed, es


def nearest_cycle_index(position, positions):
    """Index of the phase whose cycle position is closest to `position` (the cycle wraps at 2)."""
    positions = np.asarray(positions, dtype=np.float64)
    distance = np.abs(positions - position) % 2.0
    return int(np.argmin(np.minimum(distance, 2.0 - distance)))


def phase_times(grid_dir, phases):
    """Trigger time (ms after the R wave) of every phase: the median over its slices, or None."""
    times = []
    for phase in phases:
        path = Path(grid_dir) / f"Phase_{phase + 1:02d}" / NPZ_FILENAME
        if not path.is_file():  # right-ventricle-only phase
            path = Path(grid_dir) / f"Phase_{phase + 1:02d}" / RV_NPZ_FILENAME
        with np.load(path, allow_pickle=False) as data:
            if "trigger_times_ms" not in data:
                return None
            values = np.asarray(data["trigger_times_ms"], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return None
        times.append(float(np.median(values)))
    return np.asarray(times)


class PhaseMatcher:
    """Finds the phase of patient B that corresponds to a phase of patient A.

    Modes: 'landmarks' (same position between ED and ES / ES and ED), 'time' (nearest trigger
    time) and 'number' (same phase number, or the nearest available one). Curves are cached per
    result folder; call clear() when the data on disk may have changed."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.cache = {}
        self.notes = []

    def clear(self):
        self.cache = {}
        self.notes = []

    def _info(self, key, phases):
        folder = str(self.ctx.result_dir(key))
        token = (folder, tuple(phases))
        if token not in self.cache:
            volumes = cavity_volumes(folder, phases)
            positions, ed, es = cycle_positions(volumes)
            self.cache[token] = {"volumes": volumes, "positions": positions, "ed": ed, "es": es,
                                 "times": phase_times(folder, phases), "phases": list(phases)}
        return self.cache[token]

    def partner(self, mode, phase_a, phases_a, phases_b):
        """Phase number of B matching `phase_a` of A."""
        phases_a, phases_b = list(phases_a), list(phases_b)
        if phase_a not in phases_a:
            raise ValueError(f"Phase {phase_a + 1} is not available in slot A.")
        i = phases_a.index(phase_a)
        if mode == "landmarks":
            a, b = self._info("A", phases_a), self._info("B", phases_b)
            if not (np.any(a["volumes"] > 0) and np.any(b["volumes"] > 0)):
                mode = "number"  # a result without an LV has no cavity volume to find ED and ES
        if mode == "landmarks":
            return phases_b[nearest_cycle_index(a["positions"][i], b["positions"])]
        if mode == "time":
            a, b = self._info("A", phases_a), self._info("B", phases_b)
            if a["times"] is None or b["times"] is None:
                raise ValueError("Trigger times are missing in the segmentation files; choose "
                                 "another way to match phases.")
            return phases_b[int(np.argmin(np.abs(b["times"] - a["times"][i])))]
        if mode == "number":
            return phase_a if phase_a in phases_b else min(phases_b, key=lambda p: abs(p - phase_a))
        raise ValueError(f"Unknown phase matching mode: {mode!r}")

    def table(self, mode, phases_a, phases_b, name_a="A", name_b="B"):
        """Plain-text table: every phase of A, its partner in B, and both cavity volumes."""
        a, b = self._info("A", phases_a), self._info("B", phases_b)
        lines = [f"ED (largest cavity): {name_a} phase {phases_a[a['ed']] + 1:02d}, "
                 f"{name_b} phase {phases_b[b['ed']] + 1:02d}",
                 f"ES (smallest cavity): {name_a} phase {phases_a[a['es']] + 1:02d}, "
                 f"{name_b} phase {phases_b[b['es']] + 1:02d}", "",
                 f"{name_a[:12]:>12} {'vol mL':>8}   {name_b[:12]:>12} {'vol mL':>8}   cycle position A / B"]
        for i, phase in enumerate(phases_a):
            partner = self.partner(mode, phase, phases_a, phases_b)
            j = phases_b.index(partner)
            mark_a = " ED" if i == a["ed"] else " ES" if i == a["es"] else ""
            mark_b = " ED" if j == b["ed"] else " ES" if j == b["es"] else ""
            lines.append(f"{phase + 1:>9d}{mark_a:<3} {a['volumes'][i] / 1000.0:8.1f}   "
                         f"{partner + 1:>9d}{mark_b:<3} {b['volumes'][j] / 1000.0:8.1f}   "
                         f"{a['positions'][i]:.2f} / {b['positions'][j]:.2f}")
        return "\n".join(lines)


def stored_reference_phase(grid_dir, phases):
    """Reference phase recorded in the displacement files, or None."""
    for phase in phases:
        path = Path(grid_dir) / f"Phase_{phase + 1:02d}" / DISPLACEMENT_FILENAME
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


class GreyUntilUsedEdit(QLineEdit):
    """Line edit that looks greyed out while it is empty and not being edited, but can be clicked."""

    GREY = "QLineEdit { background-color: #e3e3e3; color: #8a8a8a; }"
    NAME = "QLineEdit { color: #8b0000; font-weight: bold; }"  # a typed patient name

    def __init__(self, text=""):
        super().__init__(text)
        self.textChanged.connect(self.refresh_look)
        self.refresh_look()

    def refresh_look(self, *_):
        grey = not self.text().strip() and not self.hasFocus()
        self.setStyleSheet(self.GREY if grey else self.NAME)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.refresh_look()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.refresh_look()


class SetupTab(QWidget):
    FIELDS = (
        ("name_a", "Patient A Name (e.g. Patient 1, or the Model)", None),
        ("raw_dir", "Raw CMRI DICOM Folder", True),
        ("reorg_dir", "Re-organised CMRI DICOM Folder", True),
        ("grid_dir", "Results Folder: Geometry and Displacement", True),
        ("name_b", "Patient B Name (Optional)", None),
        ("raw_dir_b", "Raw CMRI DICOM Folder", True),
        ("reorg_dir_b", "Re-organised CMRI DICOM Folder", True),
        ("grid_dir_b", "Results Folder: Geometry and Displacement", True),
        ("outer_weights", "LV Outer-Contour Weights (.h5)", False),
        ("inner_weights", "LV Inner-Contour Weights (.h5)", False),
        ("rv_outer_weights", "RV Outer-Contour Weights (.h5)", False),
        ("rv_inner_weights", "RV Inner-Contour Weights (.h5)", False),
        ("pulse_weights", "Weights (Fold_*/best_model.pth)", True),
    )

    MODEL_OF = {"outer_weights": "FCN", "inner_weights": "FCN", "rv_outer_weights": "FCN",
                "rv_inner_weights": "FCN", "pulse_weights": "PULSE"}
    INDENTED = ("outer_weights", "inner_weights", "rv_outer_weights", "rv_inner_weights",
                "pulse_weights", "raw_dir", "reorg_dir", "grid_dir", "raw_dir_b", "reorg_dir_b", "grid_dir_b")
    PATIENT_OF = {"name_a": "A", "raw_dir": "A", "reorg_dir": "A", "grid_dir": "A",
                  "name_b": "B", "raw_dir_b": "B", "reorg_dir_b": "B", "grid_dir_b": "B"}
    MODEL_KEYS = ("outer_weights", "inner_weights", "rv_outer_weights", "rv_inner_weights",
                  "pulse_weights")  # go in the AI model box

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.edits = {}
        self.b_widgets = []

        layout = QVBoxLayout(self)
        title = QLabel(APP_NAME)
        title.setStyleSheet("font-size: 26px; font-weight: bold;")
        layout.addWidget(title)
        layout.addWidget(QLabel(
            "Cardiac MRI heart analysis pipeline: Re-Organise -> Segment -> Displacement\nFolders are saved automatically and shared by "
            "every tab."))

        # two separate orange boxes: folders (slot A name first) and AI model files
        folder_box = QGroupBox("Folder Specification")
        folder_box.setObjectName("orangeBox")
        folder_form = QFormLayout(folder_box)
        model_box = QGroupBox("AI Model Specification")
        model_box.setObjectName("orangeBox")
        model_form = QFormLayout(model_box)
        headers = []
        shown_models = set()
        for key, label, is_dir in self.FIELDS:
            form = model_form if key in self.MODEL_KEYS else folder_form
            if key == "pulse_weights":
                # CineMA needs no path: its weights come from the Hugging Face cache
                cinema_header = QLabel("CineMA")
                headers.append(cinema_header)
                form.addRow(cinema_header)
                cinema_caption = QLabel("Weights")
                cinema_caption.setIndent(28)
                cinema_info = QLineEdit("After first use, cache has the weights indefinitely")
                cinema_info.setReadOnly(True)
                cinema_info.setEnabled(False)  # greyed out: nothing to set here
                cinema_info.setToolTip("CineMA loads its weights from the Hugging Face cache by "
                                       "itself; the first run downloads them if they are missing.")
                form.addRow(cinema_caption, cinema_info)
            if key in self.MODEL_OF and self.MODEL_OF[key] not in shown_models:
                shown_models.add(self.MODEL_OF[key])  # model name above its indented settings
                header = QLabel(self.MODEL_OF[key])
                headers.append(header)
                form.addRow(header)
            edit = (GreyUntilUsedEdit if key == "name_b" else QLineEdit)(getattr(ctx, key))
            edit.editingFinished.connect(lambda k=key: self.commit(k))
            self.edits[key] = edit
            if key == "name_a":
                edit.setStyleSheet(GreyUntilUsedEdit.NAME)  # patient names are bold dark red
            caption = QLabel(label)
            if key in ("name_a", "name_b"):  # bold patient names, hint stays normal
                head, _, hint = label.partition(" (")
                if key == "name_a":
                    hint = hint.replace("Patient 1", "<i>Patient 1</i>").replace("the Model", "<i>the Model</i>")
                caption.setText(f"<b>{head}</b>" + (f" ({hint}" if hint else ""))
            if key in self.INDENTED:  # the folders sit under their patient's name
                caption.setIndent(28)
            if is_dir is None:  # plain text
                form.addRow(caption, edit)
                continue
            row = path_row(edit, choose_dir=is_dir,
                           file_filter="Keras weights (*.h5);;All Files (*.*)")
            if self.PATIENT_OF.get(key) == "B":
                self.b_widgets += [caption, row]  # greyed out until Patient B has a name
            form.addRow(caption, row)
        self.gpu_edit = QLineEdit(ctx.gpu)
        self.gpu_edit.setPlaceholderText("If left blank, available GPU automatically chosen")
        tip = ("Which GPU to use. Examples:\n"
               "0  - the first GPU (most common)\n"
               "1  - the second GPU\n"
               "0,1 - make both visible (a single network still runs on the first)\n"
               "Leave blank to let the program choose automatically.")
        self.gpu_edit.setToolTip(tip)
        self.gpu_edit.editingFinished.connect(lambda: self.commit("gpu"))
        gpu_caption = QLabel("CUDA Device Index")
        headers.append(gpu_caption)  # bold, like the model names
        gpu_caption.setToolTip(tip)
        model_form.addRow(gpu_caption, self.gpu_edit)
        for box in (folder_box, model_box):
            # bold box titles; the rows inside keep the normal font
            bold = QApplication.font()
            bold.setBold(True)
            box.setFont(bold)
            for child in box.findChildren(QWidget):
                child.setFont(QApplication.font())
        for header in headers:
            header.setFont(bold)
        layout.addWidget(folder_box)
        layout.addWidget(model_box)
        self.edits["name_b"].textChanged.connect(self.update_b_enabled)
        self.update_b_enabled()

        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        refresh = QPushButton("Re-check folders and reload data")
        refresh.clicked.connect(self.recheck)
        layout.addWidget(refresh)
        layout.addStretch()
        self.recheck(emit=False)

    def update_b_enabled(self, *_):
        """Patient B's folders are greyed out until Patient B has a name."""
        named = bool(self.edits["name_b"].text().strip())
        for widget in self.b_widgets:
            widget.setEnabled(named)

    def autofill_patient_b(self, key):
        """Patient B typed the same Raw (or Re-organised) folder as patient A: the images are the
        same, so fill the other empty image folder of patient B from patient A as well."""
        pairs = {"raw_dir_b": ("raw_dir", "reorg_dir_b", "reorg_dir"),
                 "reorg_dir_b": ("reorg_dir", "raw_dir_b", "raw_dir")}
        if key not in pairs:
            return
        a_key, other_b, other_a = pairs[key]
        typed, a_value = str(getattr(self.ctx, key)).strip(), str(getattr(self.ctx, a_key)).strip()
        if not typed or not a_value or not _same_folder(typed, a_value):
            return
        if str(getattr(self.ctx, other_b)).strip() or not str(getattr(self.ctx, other_a)).strip():
            return  # the other field is already filled in, or patient A has nothing to copy
        value = str(getattr(self.ctx, other_a)).strip()
        self.ctx.set(other_b, value)
        self.edits[other_b].setText(value)

    def commit(self, key):
        widget = self.gpu_edit if key == "gpu" else self.edits[key]
        self.ctx.set(key, widget.text().strip())
        self.autofill_patient_b(key)
        self.ctx.fields_changed.emit()
        if key in ("grid_dir", "grid_dir_b", "name_a", "name_b", "raw_dir_b"):
            self.ctx.grid_changed.emit()
        self.recheck(emit=False)

    def recheck(self, emit=True):
        lines = []
        optional = ("grid_dir_b", "pulse_weights", "raw_dir_b", "reorg_dir_b",
                    "rv_outer_weights", "rv_inner_weights")
        for key, label, is_dir in self.FIELDS:
            if is_dir is None:
                continue
            value = str(getattr(self.ctx, key)).strip()
            who = (f"Patient {self.PATIENT_OF[key]} -> " if key in self.PATIENT_OF
                   else f"{self.MODEL_OF[key]} -> " if key in self.MODEL_OF else "")
            if not value:
                lines.append(f"{'\u2013' if key in optional else '\u2718'}  {who}{label.split(' (')[0]}")
                continue
            path = Path(value)
            ok = path.is_dir() if is_dir else path.is_file()
            detail = ""
            if not is_dir:  # FCN weights: must be a real .h5 file
                problem = check_h5_file(path)
                ok, detail = not problem, f"  ({problem})" if problem else ""
            elif key == "pulse_weights":
                problem, folds = check_pulse_weights(path)
                ok = not problem
                if problem:
                    detail = f"  ({problem})"
                else:
                    n_files = len(pulse_checkpoint_files(path)) if path.is_dir() else 1
                    detail = ("  (all 5 folds found)" if folds == [0, 1, 2, 3, 4] else
                              f"  ({n_files} checkpoint file(s) found"
                              + (f", folds {', '.join(map(str, folds))}" if folds else "")
                              + "; 'All folds' uses these)")
            if not ok and key in ("reorg_dir", "reorg_dir_b", "grid_dir", "grid_dir_b"):
                # output folders are created by Re-Organise / Segment when they are needed
                lines.append(f"+  {who}{label.split(' (')[0]}  (will be created)")
                continue
            mark = "\u2714" if ok else ("\u2013" if key in optional else "\u2718")
            lines.append(f"{mark}  {who}{label.split(' (')[0]}{detail}")
        lines.append("\nSlots hold: " + ("two results of ONE patient (same images)"
                                         if same_patient(self.ctx) else "TWO different patients"))
        for key in RESULT_KEYS:
            folder = Path(self.ctx.result_dir(key))
            phases = list_phases(folder) if folder.is_dir() else []
            lines.append(f"Segmented phases in slot {key} ({slot_name(self.ctx, key)}): {len(phases)}"
                         + ("  (the folder is created when Segment saves a result there)"
                            if not folder.is_dir() else ""))
        self.status.setText("\n".join(lines))
        if emit:
            self.ctx.grid_changed.emit()


class TaskTab(QWidget):
    """Settings form + Run/Cancel + progress bar + log. Subclasses build a job."""

    active_tab = None  # only one background task at a time
    ORANGE_SETTINGS = False  # True: the Settings box is orange, like the boxes on the Setup tab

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
        self.form_box.setObjectName("orangeBox" if self.ORANGE_SETTINGS else "settingsBox")
        if self.ORANGE_SETTINGS:
            self.form_box.setProperty("taskBox", True)  # bold title, normal rows (see APP_STYLE)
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
# LOOK: light red window, orange group boxes on the Setup tab
# ============================================================

APP_STYLE = """
QMainWindow, QWidget { background-color: #fdeeee; }
QTabWidget::pane { border: 1px solid #e3a9a9; top: -1px; }
QTabBar::tab { background: #f8d3d3; border: 1px solid #e3a9a9; border-bottom: none;
               padding: 8px 34px; min-width: 112px; margin-right: 2px;
               border-top-left-radius: 5px; border-top-right-radius: 5px; }
QTabBar::tab:selected { background: #fdeeee; font-weight: bold; padding-left: 34px; padding-right: 34px; }
QTabBar::tab:hover:!selected { background: #f4bdbd; }
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #ffffff; border: 1px solid #dba3a3; border-radius: 3px; padding: 2px 4px; }
QComboBox QAbstractItemView { background-color: #ffffff; selection-background-color: #f4bdbd;
                              selection-color: #000000; }
QPushButton { background-color: #f7c6c6; border: 1px solid #d99a9a; border-radius: 4px;
              padding: 4px 12px; }
QPushButton:hover { background-color: #f2b0b0; }
QPushButton:pressed { background-color: #ea9c9c; }
QPushButton:disabled { background-color: #f3dede; color: #9a8a8a; border-color: #e6c8c8; }
QGroupBox { border: 1px solid #e3a9a9; border-radius: 6px; margin-top: 14px; padding-top: 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
QGroupBox#settingsBox, QGroupBox#controlsBox { font-weight: bold; }
QGroupBox#settingsBox QWidget, QGroupBox#controlsBox QWidget { font-weight: normal; }
QGroupBox#settingsBox::title, QGroupBox#controlsBox::title { font-weight: bold; }
QGroupBox#orangeBox { background-color: #ffe6cc; border: 2px solid #f08c1e; border-radius: 8px;
                      margin-top: 16px; padding-top: 10px; }
QGroupBox#orangeBox[taskBox="true"] { font-weight: bold; }
QGroupBox#orangeBox[taskBox="true"] QWidget { font-weight: normal; }
QGroupBox#orangeBox[taskBox="true"]::title { font-weight: bold; }
QGroupBox#orangeBox::title { color: #a85200; font: bold 15px; font-weight: bold; }
QGroupBox#orangeBox QLabel, QGroupBox#orangeBox QWidget { background-color: transparent; }
QGroupBox#orangeBox QLineEdit { background-color: #ffffff; }
QGroupBox#orangeBox QLineEdit:disabled { background-color: #e6e0da; color: #7d746c;
                                         border-color: #cbbfb3; }
QGroupBox#orangeBox QComboBox, QGroupBox#orangeBox QSpinBox, QGroupBox#orangeBox QDoubleSpinBox,
QGroupBox#orangeBox QAbstractItemView { background-color: #ffffff; }
QGroupBox#orangeBox QComboBox:disabled, QGroupBox#orangeBox QSpinBox:disabled,
QGroupBox#orangeBox QDoubleSpinBox:disabled { background-color: #e6e0da; color: #7d746c;
                                              border: 1px solid #cbbfb3; }
QGroupBox#orangeBox QLabel:disabled, QGroupBox#orangeBox QCheckBox:disabled { color: #a99d9d; }
QGroupBox#orangeBox QPushButton { background-color: #ffd29a; border-color: #e0922e; }
QGroupBox#orangeBox QPushButton:hover { background-color: #ffc27a; }
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    background-color: #e4dcdc; color: #9b8f8f; border: 1px solid #d3c6c6; }
QLabel:disabled, QCheckBox:disabled { color: #a99d9d; }
QProgressBar { background-color: #ffffff; border: 1px solid #dba3a3; border-radius: 3px;
               text-align: center; }
QProgressBar::chunk { background-color: #f08c8c; }
QScrollArea { border: none; }
QSlider::groove:horizontal { height: 4px; background: #e3b5b5; border-radius: 2px; }
QSlider::handle:horizontal { background: #e07070; width: 14px; margin: -6px 0; border-radius: 7px; }
QToolTip { background-color: #fff6e8; color: #000000; border: 1px solid #f08c1e; }
"""



def check_box_style():
    """Stylesheet that draws clear square tick boxes inside the orange boxes (the tick picture is
    written once to the temp folder; without it the plain style is used)."""
    base = ("QGroupBox#orangeBox QCheckBox::indicator { width: 16px; height: 16px; "
            "border: 2px solid #f08c1e; border-radius: 3px; background-color: #ffffff; }\n"
            "QGroupBox#orangeBox QCheckBox::indicator:hover { border-color: #c96f00; }\n"
            "QGroupBox#orangeBox QCheckBox::indicator:disabled { border-color: #cbbfb3; "
            "background-color: #e6e0da; }\n")
    try:
        import tempfile
        from PyQt5.QtGui import QColor, QPainter, QPen
        folder = Path(tempfile.gettempdir()) / "FatCatsHeart"
        folder.mkdir(parents=True, exist_ok=True)
        images = {}
        for name, colour in (("tick", "#a85200"), ("tick_off", "#9b8f8f")):
            pixmap = QPixmap(16, 16)
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            pen = QPen(QColor(colour))
            pen.setWidth(2)
            painter.setPen(pen)
            painter.drawLine(3, 8, 6, 12)
            painter.drawLine(6, 12, 13, 3)
            painter.end()
            path = folder / f"{name}.png"
            if not pixmap.save(str(path)):
                return base
            images[name] = path.as_posix()
        return (base + f"QGroupBox#orangeBox QCheckBox::indicator:checked {{ image: url({images['tick']}); }}\n"
                f"QGroupBox#orangeBox QCheckBox::indicator:checked:disabled {{ image: url({images['tick_off']}); }}\n")
    except Exception:  # noqa: BLE001  (a missing picture must not stop the app)
        return base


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
    # because every step module imports shared code back from Main.
    STEP_TABS = (
        ("Re-Organise", "Reorganise", "ReorganiseTab"),
        ("Segment", "Segment", "SegmentTab"),
        ("Displacement", "Displacement", "DisplacementTab"),
        ("2D Viewer", "2DViewer", "CompareTab"),
        ("3D Viewer", "3DViewer", "ViewerTab"),
    )

    def __init__(self, use_viewer=True):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(make_app_icon())
        screen = QApplication.primaryScreen()       # as large as the screen allows, so the control panels fit
        if screen is not None:
            area = screen.availableGeometry()
            self.resize(min(1600, area.width()), min(1060, area.height()))
        else:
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
    app.setStyleSheet(APP_STYLE + check_box_style())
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
    # The step modules do `from Main import ...`. When this file is run as a script it is
    # called "__main__", so register it under its real name; otherwise Python would load a second copy.
    sys.modules.setdefault("Main", sys.modules["__main__"])
    main()
