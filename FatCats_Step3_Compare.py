"""
Fat Cat's Heart - STEP 3: DICOM slices vs segmentation results
==============================================================
Shows the original DICOM slice beside the segmentation overlay of Result A and, when a second
result exists, Result B - plus a panel with both outlines on the same image and Dice scores
between the two (this slice, this phase, and every phase). Reads lv_3d_grid.npz from step 2;
the DICOM image is read live from the path stored in that file.

GUI: CompareTab (loaded by FatCats_Main)
"""

import numpy as np
import pydicom

from functools import lru_cache
from pathlib import Path

from scipy.ndimage import (
    binary_erosion,
)

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

# shared code: FatCats_Main registers itself under this name when run as a script
from FatCats_Main import (
    NPZ_FILENAME,
    RESULT_KEYS,
    list_phases,
    load_phase,
    shared_phases,
)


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


# colours that identify the two results in the outline comparison panel
RESULT_RGB = {"A": np.array([60, 140, 255], dtype=np.float32),
              "B": np.array([255, 165, 0], dtype=np.float32)}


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


def render_segmentation(gray, labels, alpha, show_myo, show_cav, contours, labels_only):
    base = np.zeros(gray.shape + (3,), np.float32) if labels_only \
        else np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    for value, colour, show in ((1, MYOCARDIUM_RGB, show_myo), (2, CAVITY_RGB, show_cav)):
        if not show:
            continue
        mask = labels == value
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


def render_outline_comparison(gray, labels_a, labels_b, show_myo, show_cav):
    """Both results' outlines on the DICOM slice: A in blue, B in orange.

    'Myocardium' draws the outer LV contour (myocardium + cavity), 'LV cavity' the inner one."""
    base = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    for key, labels in (("A", labels_a), ("B", labels_b)):
        if labels is None:
            continue
        labels = np.asarray(labels)
        if show_myo:
            base[outline(labels > 0)] = RESULT_RGB[key]
        if show_cav:
            base[outline(labels == 2)] = RESULT_RGB[key]
    return base.clip(0, 255).astype(np.uint8)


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


def format_dice(scores):
    return "  ".join(f"{name} {'n/a' if value is None else f'{value:.3f}'}"
                     for name, value in scores.items())


@lru_cache(maxsize=256)
def load_labels_only(folder, phase):
    """Just the label volume of one phase (fast: skips the coordinate grids)."""
    with np.load(Path(folder) / f"Phase_{phase:02d}" / NPZ_FILENAME, allow_pickle=False) as data:
        labels = data["labels"].copy()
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
        result[phase] = label_dice(a, b)
    return result, skipped


def summarise_dice(per_phase):
    """Text summary: mean, worst phase for each structure."""
    lines = []
    for name in ("Myocardium", "LV cavity", "Whole LV"):
        values = [(p, s[name]) for p, s in per_phase.items() if s[name] is not None]
        if not values:
            lines.append(f"{name}: n/a")
            continue
        scores = np.array([v for _, v in values])
        worst_phase, worst = min(values, key=lambda item: item[1])
        lines.append(f"{name}: mean {scores.mean():.3f}   best {scores.max():.3f}   "
                     f"worst {worst:.3f} (phase {worst_phase:02d})")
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
        self._loaded = False

        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.advance)

        layout = QVBoxLayout(self)
        head = QLabel("3  DICOM slices vs segmentation results")
        head.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(head)

        panels = QHBoxLayout()
        self.left = ImagePanel("DICOM")
        self.panels = {key: ImagePanel(f"Result {key}") for key in RESULT_KEYS}
        self.diff_panel = ImagePanel("A vs B outlines")
        panels.addWidget(self.left, 1)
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
        row.addWidget(self.phase_slider, 1)
        row.addWidget(self.phase_label)
        sliders.addRow("Cardiac phase", row)
        row = QHBoxLayout()
        row.addWidget(self.slice_slider, 1)
        row.addWidget(self.slice_label)
        sliders.addRow("Slice (ordered by position)", row)
        layout.addLayout(sliders)

        options = QHBoxLayout()
        self.play_button = QPushButton("Play cardiac cycle")
        self.play_button.clicked.connect(self.toggle_play)
        options.addWidget(self.play_button)
        self.myo_check = QCheckBox("Myocardium")
        self.myo_check.setChecked(True)
        self.cav_check = QCheckBox("LV cavity")
        self.cav_check.setChecked(True)
        self.contour_check = QCheckBox("Outlines only")
        self.labels_check = QCheckBox("Labels only (no image)")
        self.crop_check = QCheckBox("Zoom to LV")
        self.diff_check = QCheckBox("A vs B outline panel")
        self.diff_check.setChecked(True)
        for box in (self.myo_check, self.cav_check, self.contour_check,
                    self.labels_check, self.crop_check, self.diff_check):
            box.stateChanged.connect(self.update_view)
            options.addWidget(box)
        options.addWidget(QLabel("Overlay opacity"))
        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(45)
        self.alpha_slider.setMaximumWidth(140)
        self.alpha_slider.valueChanged.connect(self.update_view)
        options.addWidget(self.alpha_slider)
        self.dice_button = QPushButton("Dice for all phases")
        self.dice_button.setToolTip("Agreement between Result A and Result B for every phase.")
        self.dice_button.clicked.connect(self.show_all_dice)
        options.addWidget(self.dice_button)
        options.addStretch()
        layout.addLayout(options)

        self.info = QLabel("")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)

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
        load_labels_only.cache_clear()
        previous = self.phases[self.phase_slider.value()] if self.phases else None
        for key in RESULT_KEYS:
            folder = Path(self.ctx.result_dir(key))
            self.phases_by_result[key] = list_phases(folder) if folder.is_dir() else []
        self.phases = shared_phases(self.phases_by_result)
        self.phase_slider.blockSignals(True)
        self.phase_slider.setRange(0, max(len(self.phases) - 1, 0))
        if previous in self.phases:
            self.phase_slider.setValue(self.phases.index(previous))
        self.phase_slider.blockSignals(False)
        self.update_view()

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
        if self.data_phase != phase:
            self.data = {key: load_phase(self.ctx.result_dir(key), phase)
                         for key in self.available_results()}
            self.data_phase = phase
        return self.data

    def show_all_dice(self):
        if len(self.available_results()) < 2:
            QMessageBox.information(self, "Dice", "Needs two results: segment with one model into "
                                    "Result A and another into Result B (step 2).")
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
        QMessageBox.information(self, "Agreement between Result A and Result B "
                                f"({len(per_phase)} phases)", text)

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    def _clear_panels(self, message):
        self.left.set_text(message)
        for panel in (*self.panels.values(), self.diff_panel):
            panel.set_text("")

    def update_view(self, *_):
        results = self.available_results()
        for key in RESULT_KEYS:
            self.panels[key].setVisible(key in results or not results)
        both = len(results) == 2
        self.diff_panel.setVisible(both and self.diff_check.isChecked())
        self.dice_button.setEnabled(both)

        if not self.phases:
            if len(results) == 2:
                msg = "Result A and Result B have no phase in common."
            else:
                msg = ("No segmented data found.\nRun step 2 (Segment) or check the result folders "
                       "on the Setup tab.")
            self._clear_panels(msg)
            self.info.setText("")
            self.phase_label.setText("-")
            self.slice_label.setText("-")
            return

        phase = self.phases[self.phase_slider.value()]
        try:
            data = self._get_data(phase)
            first = data[results[0]]
            slice_counts = {key: data[key]["labels"].shape[0] for key in results}
            nz = min(slice_counts.values())
            if self.slice_slider.maximum() != nz - 1:
                self.slice_slider.blockSignals(True)
                self.slice_slider.setRange(0, nz - 1)
                self.slice_slider.blockSignals(False)
            k = min(self.slice_slider.value(), nz - 1)

            if k >= len(first["source_files"]):
                raise ValueError("Phase file has no source_files entry for this slice.")
            source = first["source_files"][k]
            if not Path(source).is_file():
                raise FileNotFoundError(f"DICOM not found: {source}")
            image = np.asarray(read_pixels(source))

            notes = []
            if len(set(slice_counts.values())) > 1:
                notes.append(f"WARNING: the results have different slice counts {slice_counts}; "
                             "slices may not correspond.")
            labels = {}
            for key in results:
                labels[key] = data[key]["labels"][k]
                if image.shape != labels[key].shape:
                    raise ValueError(f"Image {image.shape} and result {key} labels "
                                     f"{labels[key].shape} differ in size.")
                other_source = data[key]["source_files"][k] if k < len(data[key]["source_files"]) \
                    else None
                if other_source is not None and other_source != source:
                    notes.append(f"WARNING: result {key} used a different DICOM file for this "
                                 f"slice:\n{other_source}")

            rows = slice(0, image.shape[0])
            cols = slice(0, image.shape[1])
            if self.crop_check.isChecked():
                union = np.zeros(image.shape, dtype=bool)
                for key in results:
                    union |= data[key]["outer"].any(axis=0)
                if union.any():
                    r = np.flatnonzero(union.any(axis=1))
                    c = np.flatnonzero(union.any(axis=0))
                    margin = 25
                    rows = slice(max(r[0] - margin, 0), min(r[-1] + margin + 1, image.shape[0]))
                    cols = slice(max(c[0] - margin, 0), min(c[-1] + margin + 1, image.shape[1]))

            gray = window_to_uint8(image)
            self.left.set_image(np.repeat(gray[..., None], 3, axis=2)[rows, cols])
            for key in results:
                rendered = render_segmentation(
                    gray, labels[key], self.alpha_slider.value() / 100.0,
                    self.myo_check.isChecked(), self.cav_check.isChecked(),
                    self.contour_check.isChecked(), self.labels_check.isChecked())
                self.panels[key].set_image(rendered[rows, cols])
                model = data[key]["model"]
                self.panels[key].set_title(f"Result {key}" + (f": {model}" if model else ""))
            if both and self.diff_check.isChecked():
                self.diff_panel.set_image(render_outline_comparison(
                    gray, labels["A"], labels["B"], self.myo_check.isChecked(),
                    self.cav_check.isChecked())[rows, cols])
                self.diff_panel.set_title("Outlines: A blue, B orange")

            trigger = first["trigger_times"]
            position = first["slice_positions"]
            self.phase_label.setText(f"{phase:02d}  ({self.phase_slider.value() + 1}/{len(self.phases)})")
            self.slice_label.setText(f"{k + 1}/{nz}")
            lines = [f"Phase {phase:02d}  |  slice {k + 1}/{nz}"
                     + (f"  |  position {position[k]:.1f} mm" if position is not None else "")
                     + (f"  |  trigger {trigger[k]:.0f} ms" if trigger is not None else "")]
            for key in results:
                lines.append(f"Result {key}: myocardium {int(np.sum(labels[key] == 1))} px, "
                             f"cavity {int(np.sum(labels[key] == 2))} px")
            if both:
                lines.append("Dice A vs B, this slice: " + format_dice(label_dice(labels["A"], labels["B"])))
                lines.append("Dice A vs B, whole phase: " + format_dice(
                    label_dice(data["A"]["labels"][:nz], data["B"]["labels"][:nz])))
            lines.extend(notes)
            lines.append(source)
            self.info.setText("\n".join(lines))
        except Exception as exc:  # noqa: BLE001
            self.play_timer.stop()
            self.play_button.setText("Play cardiac cycle")
            self._clear_panels(str(exc))
            self.info.setText("")
