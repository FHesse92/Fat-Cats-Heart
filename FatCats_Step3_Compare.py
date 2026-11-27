"""
Fat Cat's Heart - STEP 3: DICOM slices vs segmentation
======================================================
Shows the original DICOM slice (left) beside the segmentation overlay (right), with phase
and slice sliders, playback, overlay options and zoom. Reads lv_3d_grid.npz from step 2; the
left image is read live from the DICOM path stored in that file.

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
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

# shared code: FatCats_Main registers itself under this name when run as a script
from FatCats_Main import (
    list_phases,
    load_phase,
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


# ============================================================
# TAB
# ============================================================


class CompareTab(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.phases = []
        self.data = None
        self.data_phase = None
        self._loaded = False

        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.advance)

        layout = QVBoxLayout(self)
        head = QLabel("3  DICOM slices vs segmentation")
        head.setStyleSheet("font-size: 18px; font-weight: bold;")
        layout.addWidget(head)

        panels = QHBoxLayout()
        self.left = ImagePanel("DICOM")
        self.right = ImagePanel("Segmentation")
        panels.addWidget(self.left, 1)
        panels.addWidget(self.right, 1)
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
        for box in (self.myo_check, self.cav_check, self.contour_check,
                    self.labels_check, self.crop_check):
            box.stateChanged.connect(self.update_view)
            options.addWidget(box)
        options.addWidget(QLabel("Overlay opacity"))
        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(45)
        self.alpha_slider.setMaximumWidth(140)
        self.alpha_slider.valueChanged.connect(self.update_view)
        options.addWidget(self.alpha_slider)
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

    def reload(self):
        if not self._loaded:  # tab never opened yet; load lazily
            return
        self.data = None
        self.data_phase = None
        previous = self.phases[self.phase_slider.value()] if self.phases else None
        self.phases = list_phases(self.ctx.grid_dir) if Path(self.ctx.grid_dir).is_dir() else []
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
            self.data = load_phase(self.ctx.grid_dir, phase)
            self.data_phase = phase
        return self.data

    def update_view(self, *_):
        if not self.phases:
            msg = "No segmented data found.\nRun step 2 (Segment) or check the LV 3D grid folder on the Setup tab."
            self.left.set_text(msg)
            self.right.set_text("")
            self.info.setText("")
            self.phase_label.setText("-")
            self.slice_label.setText("-")
            return

        phase = self.phases[self.phase_slider.value()]
        try:
            data = self._get_data(phase)
            labels3d = data["labels"]
            nz = labels3d.shape[0]
            if self.slice_slider.maximum() != nz - 1:
                self.slice_slider.blockSignals(True)
                self.slice_slider.setRange(0, nz - 1)
                self.slice_slider.blockSignals(False)
            k = min(self.slice_slider.value(), nz - 1)

            if k >= len(data["source_files"]):
                raise ValueError("Phase file has no source_files entry for this slice.")
            source = data["source_files"][k]
            if not Path(source).is_file():
                raise FileNotFoundError(f"DICOM not found: {source}")
            image = np.asarray(read_pixels(source))
            labels = labels3d[k]
            if image.shape != labels.shape:
                raise ValueError(f"Image {image.shape} and labels {labels.shape} differ in size.")

            rows = slice(0, image.shape[0])
            cols = slice(0, image.shape[1])
            if self.crop_check.isChecked():
                union = data["outer"].any(axis=0)
                if union.any():
                    r = np.flatnonzero(union.any(axis=1))
                    c = np.flatnonzero(union.any(axis=0))
                    margin = 25
                    rows = slice(max(r[0] - margin, 0), min(r[-1] + margin + 1, image.shape[0]))
                    cols = slice(max(c[0] - margin, 0), min(c[-1] + margin + 1, image.shape[1]))

            gray = window_to_uint8(image)
            segmentation = render_segmentation(
                gray, labels, self.alpha_slider.value() / 100.0,
                self.myo_check.isChecked(), self.cav_check.isChecked(),
                self.contour_check.isChecked(), self.labels_check.isChecked())
            left = np.repeat(gray[..., None], 3, axis=2)
            self.left.set_image(left[rows, cols])
            self.right.set_image(segmentation[rows, cols])

            trigger = data["trigger_times"]
            position = data["slice_positions"]
            self.phase_label.setText(f"{phase:02d}  ({self.phase_slider.value() + 1}/{len(self.phases)})")
            self.slice_label.setText(f"{k + 1}/{nz}")
            self.info.setText(
                f"Phase {phase:02d}  |  slice {k + 1}/{nz}"
                + (f"  |  position {position[k]:.1f} mm" if position is not None else "")
                + (f"  |  trigger {trigger[k]:.0f} ms" if trigger is not None else "")
                + f"  |  myocardium {int(np.sum(labels == 1))} px, cavity {int(np.sum(labels == 2))} px"
                + f"\n{source}")
        except Exception as exc:  # noqa: BLE001
            self.play_timer.stop()
            self.play_button.setText("Play cardiac cycle")
            self.left.set_text(str(exc))
            self.right.set_text("")
            self.info.setText("")
