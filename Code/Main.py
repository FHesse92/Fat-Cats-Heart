"""
VentricleAI - MAIN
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


APP_NAME = "VentricleAI"


_BASE = r"E:\users\fhe5\Projects\PersonalResearch_Dreams\CardiovascularResearch"


# Everything starts blank on the very first run; whatever the user types is saved and restored next time.
DEFAULTS = {
    "raw_dir": "",
    "reorg_dir": "",
    "grid_dir": "",
    "grid_dir_b": "",
    "name_a": "Result A",
    "name_b": "Result B",
    "raw_dir_b": "",    # patient B is independent of patient A: its own folders
    "reorg_dir_b": "",
    "outer_weights": "",
    "inner_weights": "",
    "rv_outer_weights": "",
    "rv_inner_weights": "",
    "pulse_weights": "",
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
    a, b = slot_raw(ctx, "A"), slot_raw(ctx, "B")
    return bool(a) and bool(b) and _same_folder(a, b)


# ============================================================
# SHARED CONTEXT (folders) AND BACKGROUND WORKER
# ============================================================


class Context(QObject):
    """Folder settings shared by every tab; persisted with QSettings."""

    grid_changed = pyqtSignal()  # segmentation / displacement data changed on disk
    fields_changed = pyqtSignal()  # any Setup-tab field was edited

    def __init__(self):
        super().__init__()
        self.qs = QSettings("VentricleAI", "VentricleAI")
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
        folder = Path(tempfile.gettempdir()) / "VentricleAI"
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
# APP ICON: an AI-style circuit heart (embedded, so no image file is needed)
# ============================================================

ICON_PNG_BASE64 = {
    16: (
        "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAADKUlEQVR4Xh2TS2tdZRSGn+/be5/7SWxPTtIkJK0aTlEw"
        "YFEMYqwZKCKCdehvcBxbURGcFOq4A/0JgjoQcaKoUFHbDhQxsW2SkktPm5z03G/78q0lO9O13rXW+8C7DMDyzHJxJOEH"
        "xrAmSg7UGCBxSiHrU8r6HHXH+J5VjAlR83OAubbR2Oib85Xz5cTqd4H1L6KCKmAg3RAmwotnT9Mexmw1emQ8m94DY0lc"
        "fEOce9tPkHXUXuyNx3Gk6nm+RVHiUHj2zATNwZibe00K+YBh4nCJkDHGZYPgFQxX/FHi3liaKshEqew9U8rblYkSEco3"
        "9WNu1zsI8GZthndnK+kgf3T7/NMdkkQim4ft131r1GuMQ7u+vChvaZ4kdCkB79Qmed/fhSjieu0p/EFygnepWub76SEf"
        "3tq2FuP5vShm9VyV1SjgUW8EKYKBfD1k/ews0dPn6P+5TeyfwMMg4tVyhuWpEj887mNjlFoxjxs6QlHiWHDDmFY+i+1b"
        "si+v0S7kcKMktX2iSbW1YoEQTe/BzmBE35skTO1nfJJhiL53iWi/TvzvPXKFIq7RhqwHkaNvLduDIakp6zu4fdxmb9Ig"
        "/Yj2qVP0Xluhf2eH5Ow8bO6QrFygs/oSnWoFGUQn2r9bPYwo/kKlwHQpx6dbO3x2ZpH8vTrR/Ydob0Du+ecYPjgm3v0F"
        "aXfJRUp7PsfHd7ep5jJkpkvYCwsVdh/3+W3riE/qu7RmMphIibI5ml9+RXTYIjxo4I2V1myGj+q73Lx/zHajy1K1jKkW"
        "529hzAuBNdIJY1ubm2R9dpG5uiNMYtTzyFmP+qzl84d73K13mMgGkghWkL+sGnXGIJEIE1mfzf0W11t16k8GiLNopBws"
        "enzReXTSK2d9YhEMKgacVTU/ClhVdcM4kYXTBXGjRC5v/Cf7c1YO5qxc3rwj/e5YlqbLMowSUdSpwYrqT1azo2vikhvG"
        "mCB2aqeKeWutZ/cPu/bbpGm/jpv2wVHPCsZOlws2EU0TGDjnfnd+cDVNLRUqZSkGV2LRtWohm0uLjUFo/JOnBqfKE4WM"
        "Bp7HYX80Dqz51Qyiq02a3f8BYfiyqnS888oAAAAASUVORK5CYII="
    ),
    32: (
        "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"
        "rkJggg=="
    ),
    64: (
        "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"
    ),
    256: (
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


def force_windows_taskbar_icon(window):
    """Windows only: hand the heart icon straight to the window, so the taskbar button shows it
    even when the app is started from Spyder or another Python host."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from PyQt5.QtWinExtras import QtWin
        icon = make_app_icon()
        small = QtWin.toHICON(icon.pixmap(32, 32))
        big = QtWin.toHICON(icon.pixmap(256, 256))
        hwnd = int(window.winId())
        from ctypes import wintypes
        send = ctypes.windll.user32.SendMessageW
        send.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        send.restype = ctypes.c_ssize_t
        send(hwnd, 0x0080, 0, int(small))   # WM_SETICON, ICON_SMALL
        send(hwnd, 0x0080, 1, int(big))     # WM_SETICON, ICON_BIG
    except Exception as exc:  # noqa: BLE001
        print("Could not set the taskbar icon directly:", exc, flush=True)


def main():
    install_excepthook()
    if sys.platform == "win32":
        # Own taskbar identity, so Windows shows the heart icon instead of the Python icon.
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VentricleAI.App")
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
    force_windows_taskbar_icon(window)
    print("Window shown.", flush=True)
    sys.exit(app.exec_())


if __name__ == "__main__":
    # The step modules do `from Main import ...`. When this file is run as a script it is
    # called "__main__", so register it under its real name; otherwise Python would load a second copy.
    sys.modules.setdefault("Main", sys.modules["__main__"])
    main()
