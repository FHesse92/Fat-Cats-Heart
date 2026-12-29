"""
Fat Cat's Heart - DICOM slices vs segmentation results
==============================================================
Shows the original DICOM slice beside the segmentation overlay of Result A and, when a second
result exists, Result B - plus a panel with both outlines on the same image and Dice scores
between the two (this slice, this phase, and every phase). Reads lv_3d_grid.npz from Segment;
the DICOM image is read live from the path stored in that file.

GUI: CompareTab (loaded by Main)
"""

from html import escape

import os

import numpy as np
import pydicom

from functools import lru_cache
from pathlib import Path

from scipy.ndimage import (
    binary_erosion,
    map_coordinates,
)

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QGroupBox,
    QVBoxLayout,
    QWidget,
)

# shared code: Main registers itself under this name when run as a script
from Main import (
    DISPLACEMENT_FILENAME,
    NPZ_FILENAME,
    PHASE_MATCH_MODES,
    PhaseMatcher,
    RV_NPZ_FILENAME,
    RESULT_KEYS,
    list_phases,
    load_phase,
    load_rv_phase,
    same_patient,
    shared_phases,
    slot_name,
    split_lv_and_stray,
)


# the boxes of the data table under the controls: (key, caption)
DATA_COLUMNS = (("phase", "Phase"), ("slice", "Slice"), ("position", "Position"),
                ("trigger", "Trigger"), ("myo", "LV Wall"), ("cav", "LV Cavity"),
                ("rv_wall", "RV Wall"), ("rv_cav", "RV Cavity"), ("stray", "Non-LV Masks"))


def warning_html(text):
    """A warning as rich text: the word WARNING in bold dark red, the message in dark red."""
    body = escape(text).replace("\n", "<br>")
    return (f'<span style="color:#8b0000;"><b>WARNING:</b> {body}</span>')


# the Dice table: rows and columns
DICE_ROWS = (("slice", "Dice (slice)"), ("phase", "Dice (phase)"))
DICE_COLUMNS = (("Myocardium", "LV Wall"), ("LV cavity", "LV Cavity"),
                ("Whole LV", "Whole LV"), ("RV cavity", "RV Cavity"), ("RV wall", "RV Wall"))


# ============================================================
# IMAGE RENDERING
# ============================================================


@lru_cache(maxsize=1024)
def read_pixels(path):
    """Cached raw pixel array of one DICOM (for display and registration)."""
    array = pydicom.dcmread(str(path)).pixel_array
    array.setflags(write=False)
    return array


MYOCARDIUM_RGB = np.array([235, 90, 90], dtype=np.float32)


CAVITY_RGB = np.array([60, 190, 120], dtype=np.float32)


# masks that are not part of the LV (kept out of the 3D viewer, highlighted here)
STRAY_RGB = np.array([230, 60, 230], dtype=np.float32)
RV_WALL_RGB = np.array([235, 190, 50], dtype=np.float32)   # right ventricle: wall (amber)
RV_CAVITY_RGB = np.array([60, 200, 230], dtype=np.float32)  # right ventricle: cavity (cyan)


# colours that identify the two results in the outline comparison panel:
# patient A in blue (right ventricle) and light blue (left ventricle),
# patient B in red (right ventricle) and light red (left ventricle)
RESULT_LV_RGB = {"A": np.array([130, 190, 255], dtype=np.float32),
                 "B": np.array([255, 140, 140], dtype=np.float32)}
RESULT_RV_RGB = {"A": np.array([30, 90, 230], dtype=np.float32),
                 "B": np.array([215, 25, 25], dtype=np.float32)}
RESULT_RGB = RESULT_RV_RGB  # the strong colour names the patient in the panel title


class ImagePanel(QWidget):
    """Titled image area that keeps aspect ratio when resized."""

    def __init__(self, title):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel(title)
        self.title.setAlignment(Qt.AlignCenter)
        self.title.setStyleSheet("font-weight: bold;")
        self.view = QLabel()
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(1, 1)
        self.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.view.setStyleSheet("background: #101010; color: #bbbbbb;")
        layout.addWidget(self.title)
        layout.addWidget(self.view, 1)
        self._pixmap = None
        self._buffer = None

    def set_title(self, title):
        self.title.setText(title)

    def set_image(self, rgb):
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self._buffer = rgb  # keep alive while QImage reads it
        h, w, _ = rgb.shape
        self._pixmap = QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888))
        self._rescale()

    def set_text(self, text):
        self._pixmap = None
        self.view.setPixmap(QPixmap())
        self.view.setText(text)

    def _rescale(self):
        if self._pixmap is not None:
            self.view.setPixmap(self._pixmap.scaled(self.view.size(), Qt.KeepAspectRatio,
                                                    Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


def window_to_uint8(image):
    image = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(image, (0.5, 99.5))
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((image - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def render_segmentation(gray, labels, alpha, show_myo, show_cav, contours, labels_only,
                        stray=None, show_stray=False, rv=None, show_rv=False, show_rv_wall=None):
    show_rv_wall = show_rv if show_rv_wall is None else show_rv_wall
    base = np.zeros(gray.shape + (3,), np.float32) if labels_only \
        else np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    layers = [(labels == 1, MYOCARDIUM_RGB, show_myo), (labels == 2, CAVITY_RGB, show_cav)]
    if stray is not None:
        layers.append((np.asarray(stray, dtype=bool), STRAY_RGB, show_stray))
    if rv is not None:  # right ventricle (1 wall, 2 cavity), drawn only when Segment produced it
        rv = np.asarray(rv)
        layers.append((rv == 1, RV_WALL_RGB, show_rv_wall))
        layers.append((rv == 2, RV_CAVITY_RGB, show_rv))
    for mask, colour, show in layers:
        if not show:
            continue
        if not mask.any():
            continue
        if contours:
            base[mask & ~binary_erosion(mask)] = colour
        elif labels_only:
            base[mask] = colour
        else:
            base[mask] = (1.0 - alpha) * base[mask] + alpha * colour
    return base.clip(0, 255).astype(np.uint8)


def outline(mask, thickness=2):
    """Boundary pixels of a mask, about `thickness` pixels wide."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask
    return mask & ~binary_erosion(mask, iterations=thickness)


def render_outline_comparison(gray, labels_a, labels_b, show_myo, show_cav, rv_a=None, rv_b=None,
                              show_rv=True, labels_only=False, show_rv_wall=None):
    """Both results' outlines on the DICOM slice. Patient A: light blue LV, blue RV; patient B:
    light red LV, red RV.

    'LV Wall' draws the outer contour (wall + cavity), 'cavity' the inner one; the RV is drawn
    where it was segmented (rv_a / rv_b: RV labels of this slice, 1 wall, 2 cavity)."""
    base = np.zeros(gray.shape + (3,), np.float32) if labels_only \
        else np.repeat(gray[..., None], 3, axis=2).astype(np.float32)  # "labels only": no DICOM image
    for key, labels, rv in (("A", labels_a, rv_a), ("B", labels_b, rv_b)):
        if labels is not None:
            labels = np.asarray(labels)
            if show_myo:
                base[outline(labels > 0)] = RESULT_LV_RGB[key]
            if show_cav:
                base[outline(labels == 2)] = RESULT_LV_RGB[key]
        if rv is not None:  # drawn last, so the RV is never hidden by the LV
            rv = np.asarray(rv)
            # each box draws only its own line: RV Wall = outer RV contour, RV Cavity = RV cavity
            # the wall line exists only where the model gave a wall (CineMA/PULSE give a cavity only,
            # whose outline belongs to the RV Cavity box)
            if (show_myo and show_rv if show_rv_wall is None else show_rv_wall) and (rv == 1).any():
                base[outline(rv > 0)] = RESULT_RV_RGB[key]
            if show_rv:
                base[outline(rv == 2)] = RESULT_RV_RGB[key]
    return base.clip(0, 255).astype(np.uint8)


MOVED_RGB = np.array([255, 225, 0], dtype=np.float32)      # outline of the moved ED segmentation (yellow)


def moved_reference_labels(folder, phase):
    """The end-diastolic (reference) segmentation moved into `phase` by the stored displacement field.
    Every voxel of `phase` looks up the reference label at x + inverse_u(x) (inverse field, phase -> ED, stored on
    the grid of this phase). Returns (labels, reference_phase): labels (slice, row, column) uint8, 0 background,
    1 wall, 2 cavity - or (None, reason) when there is no displacement field for this phase."""
    path = Path(folder) / f"Phase_{phase + 1:02d}" / DISPLACEMENT_FILENAME
    if not path.is_file():
        return None, "no displacement field for this phase (run the Displacement tab)"
    with np.load(path, allow_pickle=False) as d:
        if "inverse_displacement" not in d.files:
            return None, "this displacement file has no inverse field (run the Displacement tab again)"
        reference = int(d["reference_phase"])
        inverse = np.asarray(d["inverse_displacement"], dtype=np.float64)
        spacing = np.asarray(d["inverse_spacing"], dtype=np.float64)
        direction = np.asarray(d["inverse_direction"], dtype=np.float64).reshape(3, 3)
    ref = load_phase(folder, reference)
    ref_inner, ref_outer = np.asarray(ref["inner"], bool), np.asarray(ref["outer"], bool) | np.asarray(ref["inner"], bool)
    if inverse.shape[:3] != ref_inner.shape:
        return None, "the displacement field and the segmentation have different shapes (run Displacement again)"
    if reference == phase:
        moved_inner, moved_outer = ref_inner, ref_outer
    else:
        to_index = np.linalg.inv(direction @ np.diag(spacing))             # patient mm -> shifts along (i, j, k)
        shifts = inverse @ to_index.T
        grids = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in ref_inner.shape], indexing="ij")
        coords = np.stack([grids[0] + shifts[..., 2], grids[1] + shifts[..., 1], grids[2] + shifts[..., 0]])
        moved_inner = map_coordinates(ref_inner.astype(np.float32), coords, order=1, mode="nearest") > 0.5
        moved_outer = map_coordinates(ref_outer.astype(np.float32), coords, order=1, mode="nearest") > 0.5
        moved_outer |= moved_inner
    labels = np.zeros(ref_inner.shape, dtype=np.uint8)
    labels[moved_outer] = 1
    labels[moved_inner] = 2
    return labels, reference


# ============================================================
# AGREEMENT BETWEEN TWO RESULTS
# ============================================================


def dice(mask_a, mask_b):
    """Dice overlap of two boolean masks; None when both are empty (nothing to compare)."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Cannot compare shapes {a.shape} and {b.shape}.")
    total = int(a.sum()) + int(b.sum())
    if total == 0:
        return None
    return 2.0 * int((a & b).sum()) / total


def label_dice(labels_a, labels_b):
    """Dice for the myocardium (1), the LV cavity (2) and the whole LV (1 + 2)."""
    a, b = np.asarray(labels_a), np.asarray(labels_b)
    return {"Myocardium": dice(a == 1, b == 1),
            "LV cavity": dice(a == 2, b == 2),
            "Whole LV": dice(a > 0, b > 0)}


def rv_wall_dice(rv_a, rv_b):
    """Dice of the two right-ventricle walls (label 1); None when either result has no RV wall."""
    if rv_a is None or rv_b is None:
        return None
    a, b = np.asarray(rv_a), np.asarray(rv_b)
    if a.shape != b.shape or not (a == 1).any() or not (b == 1).any():
        return None
    return dice(a == 1, b == 1)


def rv_cavity_dice(rv_a, rv_b):
    """Dice of the two right-ventricle cavities (label 2); None when either result has no RV."""
    if rv_a is None or rv_b is None:
        return None
    a, b = np.asarray(rv_a), np.asarray(rv_b)
    if a.shape != b.shape:
        return None
    return dice(a == 2, b == 2)


def format_dice(scores):
    return "  ".join(f"{name} {'n/a' if value is None else f'{value:.3f}'}"
                     for name, value in scores.items())


@lru_cache(maxsize=256)
def load_labels_only(folder, phase):
    """Just the label volume of one phase (fast: skips the coordinate grids)."""
    with np.load(Path(folder) / f"Phase_{phase + 1:02d}" / NPZ_FILENAME, allow_pickle=False) as data:
        labels = data["labels"].copy()
    # agreement is judged on the LV only; stray masks must not count for either result
    _, _, stray = split_lv_and_stray(labels, labels > 0, labels == 2)
    labels = np.where(stray, 0, labels).astype(labels.dtype)
    labels.setflags(write=False)
    return labels


def dice_all_phases(folder_a, folder_b, phases):
    """{phase: scores} for every shared phase; phases with differing shapes are skipped."""
    result, skipped = {}, []
    for phase in phases:
        a, b = load_labels_only(str(folder_a), phase), load_labels_only(str(folder_b), phase)
        if a.shape != b.shape:
            skipped.append(phase)
            continue
        scores = label_dice(a, b)
        rv_a, rv_b = (load_rv_phase(folder, phase, None) for folder in (folder_a, folder_b))
        scores["RV cavity"] = rv_cavity_dice(None if rv_a is None else rv_a["labels"],
                                             None if rv_b is None else rv_b["labels"])
        scores["RV wall"] = rv_wall_dice(None if rv_a is None else rv_a["labels"],
                                         None if rv_b is None else rv_b["labels"])
        result[phase] = scores
    return result, skipped


def summarise_dice(per_phase):
    """Text summary: mean, worst phase for each structure."""
    lines = []
    for name in ("Myocardium", "LV cavity", "Whole LV", "RV cavity", "RV wall"):
        values = [(p, s[name]) for p, s in per_phase.items() if s.get(name) is not None]
        name = name.replace("cavity", "Cavity").replace("wall", "Wall").replace("Myocardium", "LV Wall")
        if not values:
            lines.append(f"{name}: n/a")
            continue
        scores = np.array([v for _, v in values])
        worst_phase, worst = min(values, key=lambda item: item[1])
        lines.append(f"{name}: mean {scores.mean():.3f}   best {scores.max():.3f}   "
                     f"worst {worst:.3f} (phase {worst_phase + 1:02d})")
    return "\n".join(lines)


# ============================================================
# TAB
# ============================================================


class CompareTab(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.phases = []
        self.phases_by_result = {key: [] for key in RESULT_KEYS}
        self.data = {}
        self.data_phase = None
        self.phase_of = {}  # phase number shown for each slot (differs between two patients)
        self.matcher = PhaseMatcher(ctx)
        self.moved_cache = {}
        self._loaded = False

        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.advance)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)  # the same small space between all items
        head = QLabel("Segmentation Results on DICOM Images")
        head.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(head)

        panels = QHBoxLayout()
        self.panels = {key: ImagePanel(slot_name(ctx, key)) for key in RESULT_KEYS}
        self.diff_panel = ImagePanel("")
        for key in RESULT_KEYS:
            panels.addWidget(self.panels[key], 1)
        panels.addWidget(self.diff_panel, 1)
        layout.addLayout(panels, 1)

        sliders = QFormLayout()
        self.phase_slider = QSlider(Qt.Horizontal)
        self.phase_label = QLabel("-")
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_label = QLabel("-")
        for slider in (self.phase_slider, self.slice_slider):
            slider.setTickPosition(QSlider.TicksBelow)
            slider.valueChanged.connect(self.update_view)
        row = QHBoxLayout()
        self.match_combo = QComboBox()
        for key, label in PHASE_MATCH_MODES:
            self.match_combo.addItem(label, key)
        self.match_combo.setToolTip(
            "The phase slider follows slot A, and slot B shows the phase that matches it. "
            "ED/ES landmarks line up end diastole and end systole (largest and smallest LV cavity), "
            "so different heart rates still match.\nThe compare panel (A vs B outlines) and the "
            "Dice (per slice and for all phases) are only available for the same data matched by "
            "phase number.\n"
            "Greyed out when only one result is present.")
        self.match_combo.currentIndexChanged.connect(self._match_changed)
        self.match_button = QPushButton("Show matching table")
        self.match_button.clicked.connect(self.show_match_table)
        row.addWidget(self.match_combo, 1)
        row.addWidget(self.match_button)
        self.match_row = QWidget()
        self.match_row.setLayout(row)
        self.match_title = QLabel("Match phases by")
        sliders.addRow(self.match_title, self.match_row)
        row = QHBoxLayout()
        row.addWidget(self.phase_slider, 1)
        row.addWidget(self.phase_label)
        sliders.addRow("Cardiac phase", row)
        row = QHBoxLayout()
        row.addWidget(self.slice_slider, 1)
        row.addWidget(self.slice_label)
        sliders.addRow("Slice (ordered by position)", row)
        row = QHBoxLayout()
        self.slice_slider_b = QSlider(Qt.Horizontal)
        self.slice_slider_b.setTickPosition(QSlider.TicksBelow)
        self.slice_slider_b.valueChanged.connect(self.update_view)
        self.slice_label_b = QLabel("-")
        row.addWidget(self.slice_slider_b, 1)
        row.addWidget(self.slice_label_b)
        self.slice_row_b = QWidget()
        self.slice_row_b.setLayout(row)
        self.slice_title_b = QLabel("Slice, slot B (different patient)")
        sliders.addRow(self.slice_title_b, self.slice_row_b)
        settings_box = QGroupBox("Settings")
        settings_box.setObjectName("orangeBox")
        settings_box.setProperty("taskBox", True)  # bold title, normal rows (see APP_STYLE)
        settings_layout = QVBoxLayout(settings_box)
        settings_layout.addLayout(sliders)

        options = QHBoxLayout()
        self.play_button = QPushButton("Play cardiac cycle")
        self.play_button.clicked.connect(self.toggle_play)
        options.addWidget(self.play_button)
        self.myo_check = QCheckBox("LV Wall")
        self.myo_check.setChecked(True)
        self.cav_check = QCheckBox("LV Cavity")
        self.cav_check.setChecked(True)
        self.contour_check = QCheckBox("Outlines Only")
        self.labels_check = QCheckBox("Labels Only (No Image)")
        self.rv_check = QCheckBox("RV Cavity")
        self.rv_check.setChecked(True)
        self.rv_check.setToolTip("Shows the right-ventricle cavity (cyan), when Segment has "
                                 "segmented the RV for this result.")
        self.rv_wall_check = QCheckBox("RV Wall")
        self.rv_wall_check.setChecked(True)
        self.rv_wall_check.setToolTip("Shows the right-ventricle wall (amber). Only the FCN gives an RV "
                                      "wall; CineMA and PULSE segment the cavity only.")
        self.stray_check = QCheckBox("Highlight Non-LV Masks")
        self.stray_check.setChecked(True)
        self.stray_check.setToolTip("Masks that are not part of the LV are drawn in magenta. "
                                    "They are left out of the 3D viewer and the Dice scores.")
        self.moved_check = QCheckBox("Moved ED Segmentation")
        self.moved_check.setToolTip("Draws the end-diastolic segmentation, moved into the shown phase by the "
                                    "displacement field, as a yellow outline on the image (LV Wall = outer "
                                    "outline, LV Cavity = inner outline). Compare it with your real segmentation: "
                                    "the gap shows where the field does not follow it. Needs the Displacement "
                                    "tab to have been run. The Information box gives the Dice overlap.")
        self.crop_check = QCheckBox("Zoom to Heart")
        self.diff_check = QCheckBox("Compare Panel")
        self.diff_check.setChecked(True)
        self.diff_check.setToolTip("Outlines of both results on one DICOM slice. Only available for the "
                                   "same data with 'Match phases by' set to phase number.")
        for box in (self.myo_check, self.cav_check, self.rv_wall_check, self.rv_check, self.contour_check,
                    self.labels_check, self.stray_check, self.moved_check, self.crop_check, self.diff_check):
            box.stateChanged.connect(self.update_view)
            options.addWidget(box)
        options.addWidget(QLabel("Overlay opacity"))
        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(45)
        self.alpha_slider.setMaximumWidth(140)
        self.alpha_slider.valueChanged.connect(self.update_view)
        options.addWidget(self.alpha_slider)
        self.dice_button = QPushButton("Dice for all phases")  # sits next to the Dice table below
        self.dice_button.setToolTip("Agreement between Result A and Result B for every phase.")
        self.dice_button.clicked.connect(self.show_all_dice)
        options.addStretch()
        settings_layout.addLayout(options)
        layout.addWidget(settings_box)

        # one row per patient: the name, then a box each for the phase and the slice data
        information_box = QGroupBox("Information")
        information_box.setObjectName("orangeBox")
        information_box.setProperty("taskBox", True)  # bold title, normal rows (see APP_STYLE)
        information_layout = QVBoxLayout(information_box)
        self.phase_box = QWidget()
        grid = QGridLayout(self.phase_box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)
        self.data_row_widgets, self.phase_names, self.data_values = {}, {}, {}
        for column, (_, caption) in enumerate(DATA_COLUMNS, start=1):  # captions sit above the boxes
            head = QLabel(caption)
            head.setAlignment(Qt.AlignCenter)
            grid.addWidget(head, 0, column)
        for row, key in enumerate(RESULT_KEYS, start=1):
            name = QLabel(slot_name(ctx, key))
            grid.addWidget(name, row, 0)
            widgets, values = [name], {}
            for column, (field, _) in enumerate(DATA_COLUMNS, start=1):
                value = QLabel("-")
                value.setAlignment(Qt.AlignCenter)
                value.setMinimumWidth(64)
                value.setStyleSheet("border: 1px solid #b98a8a; border-radius: 3px; "
                                    "background: #ffffff; padding: 2px 8px;")
                grid.addWidget(value, row, column)
                widgets.append(value)
                values[field] = value
            self.phase_names[key], self.data_values[key] = name, values
            self.data_row_widgets[key] = widgets
        grid.setColumnStretch(len(DATA_COLUMNS) + 1, 1)
        information_layout.addWidget(self.phase_box)

        # Dice table (same data, phase-number matching): one row per scope, one box per structure
        self.dice_box = QWidget()  # the table and, next to it, the all-phases button
        dice_row = QHBoxLayout(self.dice_box)
        dice_row.setContentsMargins(0, 0, 0, 0)
        dice_table = QWidget()
        dgrid = QGridLayout(dice_table)
        dgrid.setContentsMargins(0, 0, 0, 0)
        dgrid.setHorizontalSpacing(6)
        dgrid.setVerticalSpacing(3)
        self.dice_values = {}
        for column, (_, caption) in enumerate(DICE_COLUMNS, start=1):
            head = QLabel(caption)
            head.setAlignment(Qt.AlignCenter)
            dgrid.addWidget(head, 0, column)
        for row, (scope, caption) in enumerate(DICE_ROWS, start=1):
            dgrid.addWidget(QLabel(caption), row, 0)
            self.dice_values[scope] = {}
            for column, (field, _) in enumerate(DICE_COLUMNS, start=1):
                value = QLabel("-")
                value.setAlignment(Qt.AlignCenter)
                value.setMinimumWidth(64)
                value.setStyleSheet("border: 1px solid #b98a8a; border-radius: 3px; "
                                    "background: #ffffff; padding: 2px 8px;")
                dgrid.addWidget(value, row, column)
                self.dice_values[scope][field] = value
        dice_row.addWidget(dice_table)
        dice_row.addSpacing(10)
        dice_row.addWidget(self.dice_button, 0, Qt.AlignVCenter)
        dice_row.addStretch()
        self.dice_box.setVisible(False)
        information_layout.addWidget(self.dice_box)

        self.info = QLabel("")
        self.info.setWordWrap(True)
        information_layout.addWidget(self.info)
        layout.addWidget(information_box)

        ctx.grid_changed.connect(self.reload)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._loaded:
            self._loaded = True
            self.reload()

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    def available_results(self):
        return [key for key in RESULT_KEYS if self.phases_by_result.get(key)]

    def reload(self):
        if not self._loaded:  # tab never opened yet; load lazily
            return
        self.data = {}
        self.data_phase = None
        self.moved_cache = {}
        self.matcher.clear()
        load_labels_only.cache_clear()
        previous = self.phases[self.phase_slider.value()] if self.phases else None
        for key in RESULT_KEYS:
            folder = Path(self.ctx.result_dir(key))
            self.phases_by_result[key] = list_phases(folder) if folder.is_dir() else []
        self._check_same_images()
        self.phases = self._phase_list()
        self.phase_slider.blockSignals(True)
        self.phase_slider.setRange(0, max(len(self.phases) - 1, 0))
        if previous in self.phases:
            self.phase_slider.setValue(self.phases.index(previous))
        self.phase_slider.blockSignals(False)
        self.update_view()

    def _stored_sources(self, key, phase):
        """DICOM files (normalised paths) a result's phase was segmented from, or None."""
        folder = Path(self.ctx.result_dir(key)) / f"Phase_{phase + 1:02d}"
        for name in (NPZ_FILENAME, RV_NPZ_FILENAME):
            file = folder / name
            if file.is_file():
                try:
                    with np.load(file, allow_pickle=False) as data:
                        if "source_files" in data:
                            return [os.path.normcase(os.path.abspath(str(f)))
                                    for f in data["source_files"]]
                except Exception:  # noqa: BLE001
                    return None
        return None

    def _check_same_images(self):
        """Do slots A and B hold segmentations of the same DICOM slices? Decided from the files
        the results were made from (not from the folders typed on the Setup tab)."""
        self._same_images_flag = None
        if len(self.available_results()) != 2:
            return
        common = sorted(set(self.phases_by_result["A"]) & set(self.phases_by_result["B"]))
        if common:
            a, b = (self._stored_sources(key, common[0]) for key in RESULT_KEYS)
            if a is not None and b is not None:
                self._same_images_flag = a == b
                return
        self._same_images_flag = same_patient(self.ctx)  # no file lists to compare: use the folders

    def _same_images(self):
        """True when both results come from the same DICOM slices (compare panel and Dice allowed)."""
        flag = getattr(self, "_same_images_flag", None)
        return same_patient(self.ctx) if flag is None else flag

    def _different(self):
        """True when both slots hold results made from different DICOM images (two patients)."""
        return len(self.available_results()) == 2 and not self._same_images()

    def _phase_list(self):
        """Phases on the slider: those both results have, or - for two patients - slot A's."""
        if self._different():
            return list(self.phases_by_result["A"])
        return shared_phases(self.phases_by_result)

    def _match_changed(self, *_):
        self.data_phase = None
        self.update_view()

    def show_match_table(self):
        if len(self.available_results()) < 2:
            QMessageBox.information(self, "Phase matching", "Phase matching needs two "
                                    "results (slot A and slot B).")
            return
        try:
            text = self.matcher.table(self.match_combo.currentData(), self.phases_by_result["A"],
                                      self.phases_by_result["B"], slot_name(self.ctx, "A"),
                                      slot_name(self.ctx, "B"))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Phase matching", str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Matched cardiac phases")
        layout = QVBoxLayout(dialog)
        view = QPlainTextEdit(text)
        view.setReadOnly(True)
        view.setStyleSheet("font-family: Consolas, 'Courier New', monospace;")
        layout.addWidget(view)
        dialog.resize(720, 520)
        dialog.exec_()

    def toggle_play(self):
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.play_button.setText("Play cardiac cycle")
        elif len(self.phases) > 1:
            self.play_timer.start(100)
            self.play_button.setText("Stop playback")

    def advance(self):
        self.phase_slider.setValue((self.phase_slider.value() + 1) % len(self.phases))

    def _get_data(self, phase):
        mode = self.match_combo.currentData()
        if self.data_phase != (phase, mode):
            results = self.available_results()
            self.phase_of = {key: phase for key in results}
            if len(results) == 2:  # also for two models on the same data: each finds its own ED / ES
                self.phase_of["B"] = self.matcher.partner(
                    mode, phase, self.phases_by_result["A"], self.phases_by_result["B"])
            self.data = {key: load_phase(self.ctx.result_dir(key), self.phase_of[key])
                         for key in results}
            self.data_phase = (phase, mode)
        return self.data

    def _moved(self, key, phase):
        """(labels, reference phase) or (None, reason) from moved_reference_labels, cached per file version."""
        folder = Path(self.ctx.result_dir(key))
        path = folder / f"Phase_{phase + 1:02d}" / DISPLACEMENT_FILENAME
        try:
            stamp = (path.stat().st_mtime_ns, path.stat().st_size)
        except OSError:
            stamp = None
        cached = self.moved_cache.get((key, phase))
        if cached is None or cached[0] != stamp:
            try:
                cached = (stamp, moved_reference_labels(folder, phase))
            except Exception as error:  # noqa: BLE001 - shown as a note, never stops the view
                cached = (stamp, (None, f"the moved segmentation could not be computed ({error})"))
            if len(self.moved_cache) > 12:
                self.moved_cache.clear()
            self.moved_cache[(key, phase)] = cached
        return cached[1]

    def show_all_dice(self):
        if len(self.available_results()) == 2 and self._same_images() and \
                self.match_combo.currentData() != "number":
            QMessageBox.information(self, "Dice", "Dice for all phases pairs identical phase numbers, "
                                    "so it needs 'Match phases by' set to phase number.")
            return
        if len(self.available_results()) == 2 and not self._same_images():
            QMessageBox.information(self, "Dice", "The two patients have different images, so their "
                                    "segmentations cannot be compared voxel by voxel.")
            return
        if len(self.available_results()) < 2:
            QMessageBox.information(self, "Dice", "Needs two results on the same images: segment "
                                    "them for both patients in the Segment tab.")
            return
        try:
            per_phase, skipped = dice_all_phases(self.ctx.result_dir("A"), self.ctx.result_dir("B"),
                                                 self.phases)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Dice", str(exc))
            return
        text = summarise_dice(per_phase) if per_phase else "No phases could be compared."
        if skipped:
            text += f"\n\nSkipped (different image sizes): {skipped}"
        QMessageBox.information(self, f"Agreement ({len(per_phase)} phases)", text)

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    def _fill_dice(self, data, labels, index, counts, first):
        """Dice of A vs B for the shown slice and for the whole phase, one box per structure."""
        nz = counts[first]
        rv = {key: data[key]["rv"] for key in RESULT_KEYS}
        slice_scores = label_dice(labels["A"], labels["B"])
        slice_rv = (None if rv["A"] is None else rv["A"]["labels"][index["A"]],
                    None if rv["B"] is None else rv["B"]["labels"][index["B"]])
        slice_scores["RV cavity"] = rv_cavity_dice(*slice_rv)
        slice_scores["RV wall"] = rv_wall_dice(*slice_rv)
        phase_scores = label_dice(data["A"]["labels"][:nz], data["B"]["labels"][:nz])
        phase_rv = (None if rv["A"] is None else rv["A"]["labels"][:nz],
                    None if rv["B"] is None else rv["B"]["labels"][:nz])
        phase_scores["RV cavity"] = rv_cavity_dice(*phase_rv)
        phase_scores["RV wall"] = rv_wall_dice(*phase_rv)
        for scope, scores in (("slice", slice_scores), ("phase", phase_scores)):
            for field, _ in DICE_COLUMNS:
                value = scores.get(field)
                self.dice_values[scope][field].setText("n/a" if value is None else f"{value:.3f}")

    def _clear_table(self):
        """Empty the data table (no data, or an error while showing the phase)."""
        self.phase_box.setVisible(False)
        self.dice_box.setVisible(False)
        for key in RESULT_KEYS:
            for label in self.data_values[key].values():
                label.setText("-")

    def _fill_table(self, results, data, index, counts):
        """One row per patient: name, phase and the slice data, each in its own box."""
        self.phase_box.setVisible(True)
        for key in RESULT_KEYS:
            for widget in self.data_row_widgets[key]:
                widget.setVisible(key in results)
        for key in results:
            k = index[key]
            labels = data[key]["labels"][k]
            trigger = data[key]["trigger_times"]
            position = data[key]["slice_positions"]
            stray_total = int(np.sum(data[key]["stray"]))
            has_lv = data[key].get("has_lv", True)
            rv = data[key]["rv"]
            values = {
                "phase": f"{self.phase_of[key] + 1:02d}",
                "slice": f"{k + 1}/{counts[key]}",
                "position": "-" if position is None or k >= len(position) else f"{position[k]:.1f} mm",
                "trigger": "-" if trigger is None or k >= len(trigger) else f"{trigger[k]:.0f} ms",
                "myo": f"{int(np.sum(labels == 1))} px" if has_lv else "-",
                "cav": f"{int(np.sum(labels == 2))} px" if has_lv else "-",
                "rv_wall": "-" if rv is None else f"{int(np.sum(rv['labels'][k] == 1))} px",
                "rv_cav": "-" if rv is None else f"{int(np.sum(rv['labels'][k] == 2))} px",
                "stray": f"{int(np.sum(data[key]['stray'][k]))} px" if stray_total else "-",
            }
            self.phase_names[key].setText(slot_name(self.ctx, key))
            for field, text in values.items():
                self.data_values[key][field].setText(text)
            self.data_values[key]["stray"].setToolTip(
                f"{stray_total} px in the whole phase (left out of the 3D viewer)" if stray_total else "")
            self.phase_names[key].setToolTip("" if has_lv else "No LV result for this patient")

    def _clear_panels(self, message):
        self._clear_table()
        for panel in (*self.panels.values(), self.diff_panel):
            panel.set_text("")
        self.panels[RESULT_KEYS[0]].set_text(message)  # the message goes in the first image panel

    def update_view(self, *_):
        results = self.available_results()
        for key in RESULT_KEYS:
            self.panels[key].setVisible(key in results or not results)
        both = len(results) == 2
        different = both and not self._same_images()  # two patients: each has its own images
        same = both and not different
        # the compare panel (and the per-slice Dice) only make sense for the same data matched by
        # phase number: then A and B show the very same phase
        compare = same and self.match_combo.currentData() == "number"
        self.diff_panel.setVisible(compare and self.diff_check.isChecked())
        self.diff_check.setEnabled(compare)
        name = lambda key: f'<b style="color:#8b0000;">{escape(slot_name(self.ctx, key))}</b>'
        self.dice_button.setToolTip(f"<div>Agreement between {name('A')} and {name('B')} "
                                    "for every phase.</div>")
        self.dice_button.setEnabled(compare)  # same data and phase-number matching only
        self.slice_row_b.setVisible(different)
        self.slice_title_b.setVisible(different)
        self.match_row.setEnabled(both)  # always shown, greyed out when only one result is present
        self.match_title.setEnabled(both)

        if not self.phases:
            if len(results) == 2:
                msg = "Slot A and slot B have no phase in common."
            else:
                msg = ("No segmented data found.\nRun Segment or check the result folders "
                       "on the Setup tab.")
            self._clear_panels(msg)
            self.info.setText("")
            self.phase_label.setText("-")
            self.slice_label.setText("-")
            return

        phase = self.phases[self.phase_slider.value()]
        try:
            data = self._get_data(phase)
            slice_counts = {key: data[key]["labels"].shape[0] for key in results}

            # slice index per slot: one shared slider for one patient, one slider each for two
            sliders = {results[0]: self.slice_slider}
            for key in results[1:]:
                sliders[key] = self.slice_slider_b if different else self.slice_slider
            if different:
                counts = dict(slice_counts)
            else:
                counts = {key: min(slice_counts.values()) for key in results}
            index = {}
            for key in results:
                slider = sliders[key]
                if slider.maximum() != counts[key] - 1:
                    slider.blockSignals(True)
                    slider.setRange(0, counts[key] - 1)
                    slider.blockSignals(False)
                index[key] = min(slider.value(), counts[key] - 1)

            self._fill_table(results, data, index, counts)  # numbers first: they never go stale

            notes = []
            if same and len(set(slice_counts.values())) > 1:
                notes.append(warning_html(f"the results have different slice counts {slice_counts}; "
                                          "slices may not correspond."))
            lines = []
            sources, images, labels = {}, {}, {}
            for key in results:
                k = index[key]
                files = data[key]["source_files"]
                if k >= len(files):
                    raise ValueError(f"Slot {key}: phase file has no source_files entry for slice {k + 1}.")
                sources[key] = files[k]
                if not Path(files[k]).is_file():
                    raise FileNotFoundError(f"DICOM not found: {files[k]}")
                images[key] = np.asarray(read_pixels(files[k]))
                labels[key] = data[key]["labels"][k]
                if images[key].shape != labels[key].shape:
                    raise ValueError(f"Slot {key}: image {images[key].shape} and labels "
                                     f"{labels[key].shape} differ in size.")
            if same and len(results) == 2 and sources["A"] != sources["B"]:
                notes.append(warning_html("the two results used different DICOM files for this "
                                          f"slice\n{slot_name(self.ctx, 'A')}: {sources['A']}\n"
                                          f"{slot_name(self.ctx, 'B')}: {sources['B']}"))

            def window(key):
                """Rows/columns to show for one slot (whole image, or zoomed to the LV)."""
                shape = images[key].shape
                rows, cols = slice(0, shape[0]), slice(0, shape[1])
                if self.crop_check.isChecked():
                    keys = results if not different else [key]
                    union = np.zeros(shape, dtype=bool)
                    for other in keys:
                        union |= data[other]["outer"].any(axis=0)
                        if data[other]["rv"] is not None and (self.rv_check.isChecked() or self.rv_wall_check.isChecked()):
                            union |= data[other]["rv"]["outer"].any(axis=0)
                    if union.any():
                        r = np.flatnonzero(union.any(axis=1))
                        c = np.flatnonzero(union.any(axis=0))
                        margin = 25
                        rows = slice(max(r[0] - margin, 0), min(r[-1] + margin + 1, shape[0]))
                        cols = slice(max(c[0] - margin, 0), min(c[-1] + margin + 1, shape[1]))
                return rows, cols

            gray = {key: window_to_uint8(images[key]) for key in results}
            first = results[0]
            for key in results:
                rendered = render_segmentation(
                    gray[key], labels[key], self.alpha_slider.value() / 100.0,
                    self.myo_check.isChecked(), self.cav_check.isChecked(),
                    self.contour_check.isChecked(), self.labels_check.isChecked(),
                    stray=data[key]["stray"][index[key]], show_stray=self.stray_check.isChecked(),
                    rv=None if data[key]["rv"] is None else data[key]["rv"]["labels"][index[key]],
                    show_rv=self.rv_check.isChecked(), show_rv_wall=self.rv_wall_check.isChecked())
                if self.moved_check.isChecked():
                    moved, why = self._moved(key, self.phase_of[key])
                    if moved is None:
                        notes.append(f"<i>{escape(slot_name(self.ctx, key))}: {escape(str(why))}</i>")
                    elif moved.shape != data[key]["labels"].shape:
                        notes.append(f"<i>{escape(slot_name(self.ctx, key))}: the moved segmentation has a "
                                     "different shape from the segmentation (run Displacement again)</i>")
                    else:
                        k = index[key]
                        rendered = rendered.copy()
                        if self.myo_check.isChecked():
                            rendered[outline(moved[k] > 0, 1)] = MOVED_RGB
                        if self.cav_check.isChecked():
                            rendered[outline(moved[k] == 2, 1)] = MOVED_RGB
                        real = np.asarray(data[key]["labels"])

                        def score(a, b):
                            value = dice(a, b)
                            return "-" if value is None else f"{value:.3f}"
                        lines.append(
                            f'<b style="color:#8b0000;">{escape(slot_name(self.ctx, key))}</b>: '
                            f"ED segmentation moved into this phase (yellow outline), Dice with the real "
                            f"segmentation: this slice: cavity {score(moved[k] == 2, real[k] == 2)}, "
                            f"wall+cavity {score(moved[k] > 0, real[k] > 0)}; all slices: cavity "
                            f"{score(moved == 2, real == 2)}, wall+cavity {score(moved > 0, real > 0)}")
                rows, cols = window(key)
                self.panels[key].set_image(rendered[rows, cols])
                self.panels[key].set_title(slot_name(self.ctx, key))  # just the Patient Name
            if compare and self.diff_check.isChecked():
                rows, cols = window(first)
                def rv_slice(key):
                    rv = data[key]["rv"] if key in data else None
                    return None if rv is None else rv["labels"][index[key]]
                self.diff_panel.set_image(render_outline_comparison(
                    gray[first], labels["A"], labels["B"], self.myo_check.isChecked(),
                    self.cav_check.isChecked(), rv_slice("A"), rv_slice("B"),
                    self.rv_check.isChecked(), self.labels_check.isChecked(),
                    self.rv_wall_check.isChecked())[rows, cols])
                def coloured(key):  # bright blue for patient A, bright red for patient B
                    r, g, b = (int(v) for v in RESULT_RGB[key])
                    return (f'<span style="color:#{r:02x}{g:02x}{b:02x};">'
                            f"{escape(slot_name(self.ctx, key))}</span>")
                self.diff_panel.set_title(  # rich text: the div makes Qt read the tags
                    f"<div>{coloured('A')} vs. {coloured('B')}</div>")

            self.phase_label.setText(f"{phase + 1:02d}  ({self.phase_slider.value() + 1}/{len(self.phases)})")
            self.slice_label.setText(f"{index[first] + 1}/{counts[first]}")
            if different:
                self.slice_label_b.setText(f"{index[results[1]] + 1}/{counts[results[1]]}")
            self.dice_box.setVisible(compare)
            if compare:
                self._fill_dice(data, labels, index, counts, first)
            lines.extend(notes)
            # rich text (the div makes Qt read the tags); the warnings are already html
            self.info.setText("<div>" + "<br>".join(lines) + "</div>" if lines else "")
        except Exception as exc:  # noqa: BLE001
            self.play_timer.stop()
            self.play_button.setText("Play cardiac cycle")
            self._clear_panels(str(exc))
            self.info.setText("")
