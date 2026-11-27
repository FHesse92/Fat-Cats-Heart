"""
Fat Cat's Heart - STEP 4: displacement (Demons registration)
============================================================
Registers the end-diastolic (ED) volume to every other phase using the DICOM intensities
referenced by the segmentation files, and saves lv_displacement.npz beside each phase's
lv_3d_grid.npz: a forward ED->phase field on the ED grid and (optionally) an inverse
phase->ED field on the phase grid, in patient-coordinate millimetres.

Needs SimpleITK.

Backend: run_displacement(ctl, ...)
GUI:     DisplacementTab (loaded by FatCats_Main)
"""

import numpy as np
import pydicom

from pathlib import Path

from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QSpinBox,
)

# shared code: FatCats_Main registers itself under this name when run as a script
from FatCats_Main import (
    DISPLACEMENT_FILENAME,
    RESULT_KEYS,
    TaskTab,
    detect_ed_phase,
    list_phases,
    load_phase,
    slot_name,
)


# ============================================================
# VOLUME LOADING AND GEOMETRY
# ============================================================


def read_intensity_volume(source_files):
    slices = []
    for filename in source_files:
        ds = pydicom.dcmread(str(filename))
        image = ds.pixel_array.astype(np.float32)
        if image.ndim != 2:
            raise ValueError(f"Expected 2D SAX DICOM: {filename}")
        image = image * float(getattr(ds, "RescaleSlope", 1.0))
        image = image + float(getattr(ds, "RescaleIntercept", 0.0))
        slices.append(image)
    if len({a.shape for a in slices}) != 1:
        raise ValueError(f"Slice dimensions differ: {sorted({a.shape for a in slices})}")
    return np.stack(slices, axis=0)


def geometry_from_coordinate_grids(x, y, z):
    """Regular orthogonal SimpleITK geometry (spacing, direction, origin) from saved grids.
    Array order is (slice,row,column); SimpleITK order is (column,row,slice)."""
    grids = [np.asarray(a, dtype=np.float64) for a in (x, y, z)]
    if not (grids[0].shape == grids[1].shape == grids[2].shape):
        raise ValueError("Coordinate grids have different shapes.")
    if grids[0].ndim != 3 or min(grids[0].shape) < 2:
        raise ValueError("Expected a 3D coordinate grid with >=2 samples per axis.")

    p0 = np.array([g[0, 0, 0] for g in grids])
    basis = []
    for axis, index in ((2, (0, 0, 1)), (1, (0, 1, 0)), (0, (1, 0, 0))):
        delta = np.array([g[index] for g in grids]) - p0
        step = float(np.linalg.norm(delta))
        if step <= 1e-8:
            raise ValueError(f"Invalid coordinate spacing on array axis {axis}.")
        basis.append(delta / step)

    direction_matrix = np.column_stack(basis)
    if not np.allclose(direction_matrix.T @ direction_matrix, np.eye(3), atol=2e-3):
        raise ValueError("The saved coordinate grid is not orthogonal. Resample the DICOM "
                         "volume to a regular orthogonal grid before Demons registration.")

    nz, ny, nx = grids[0].shape
    sx = np.median(np.linalg.norm(np.stack([np.diff(g, axis=2) for g in grids], axis=-1), axis=-1))
    sy = np.median(np.linalg.norm(np.stack([np.diff(g, axis=1) for g in grids], axis=-1), axis=-1))
    sz = np.median(np.linalg.norm(np.stack([np.diff(g, axis=0) for g in grids], axis=-1), axis=-1))
    if min(sx, sy, sz) <= 1e-8:
        raise ValueError("Could not determine positive voxel spacing.")

    D = direction_matrix @ np.diag([sx, sy, sz])
    for k, j, i in ((0, 0, 0), (nz - 1, 0, 0), (0, ny - 1, 0), (0, 0, nx - 1),
                    (nz // 2, ny // 2, nx // 2)):
        predicted = p0 + D @ np.array([i, j, k], dtype=float)
        actual = np.array([g[k, j, i] for g in grids])
        if np.linalg.norm(predicted - actual) > max(sx, sy, sz) * 0.15:
            raise ValueError("Coordinate grid is not sufficiently regular for this registration "
                             "implementation. Resample to a common grid first.")

    return (tuple(float(v) for v in (sx, sy, sz)),
            tuple(float(v) for v in direction_matrix.ravel()),
            tuple(float(v) for v in p0))


def normalize_mri(array):
    array = np.asarray(array, dtype=np.float32)
    lo, hi = np.percentile(array, [1, 99])
    if hi <= lo:
        raise ValueError("MRI volume has no useful intensity range.")
    return np.clip((array - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


# ============================================================
# DEMONS REGISTRATION
# ============================================================


def run_displacement(ctl, grid_dir, reference, iterations, smoothing,
                     compute_inverse=True, skip_existing=True):
    """Demons registration: ED (fixed) -> every other phase (moving), forward and inverse."""
    import SimpleITK as sitk

    grid_dir = Path(grid_dir)
    phases = list_phases(grid_dir)
    if not phases:
        raise FileNotFoundError(f"No segmented phases in {grid_dir}. Run step 2 first.")

    if reference is None:
        reference, volumes, smooth = detect_ed_phase(grid_dir, phases)
        ctl.log("LV cavity volume by phase (mm^3):")
        for phase, volume, filtered in zip(phases, volumes, smooth):
            marker = "  <-- AUTO ED" if phase == reference else ""
            ctl.log(f"  Phase {phase:02d}: {volume:,.1f} (smoothed {filtered:,.1f}){marker}")
    if reference not in phases:
        raise ValueError(f"Reference phase {reference} is not available.")
    ctl.log(f"End-diastolic reference phase: {reference:02d}")

    def make_image(array, spacing, direction, origin):
        image = sitk.GetImageFromArray(array.astype(np.float32))
        image.SetSpacing(spacing)
        image.SetDirection(direction)
        image.SetOrigin(origin)
        return image

    def demons_field(fixed, moving):
        """Displacement field on the fixed grid (physical mm)."""
        moving_on_fixed = sitk.Resample(moving, fixed, sitk.Transform(3, sitk.sitkIdentity),
                                        sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        matcher = sitk.HistogramMatchingImageFilter()
        matcher.SetNumberOfHistogramLevels(128)
        matcher.SetNumberOfMatchPoints(7)
        matcher.ThresholdAtMeanIntensityOn()
        moving_on_fixed = matcher.Execute(moving_on_fixed, fixed)
        demons = sitk.DemonsRegistrationFilter()
        demons.SetNumberOfIterations(int(iterations))
        demons.SetStandardDeviations(float(smoothing))
        return sitk.GetArrayFromImage(demons.Execute(fixed, moving_on_fixed)).astype(np.float32)

    def intensity(data):
        missing = [f for f in data["source_files"] if not Path(f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Source DICOM not found: {missing[0]} (+{len(missing) - 1} more). The "
                "segmentation files store absolute paths; keep the images where they were.")
        return normalize_mri(read_intensity_volume(data["source_files"]))

    ref = load_phase(grid_dir, reference)
    ref_array = intensity(ref)
    spacing, direction, origin = geometry_from_coordinate_grids(ref["x"], ref["y"], ref["z"])
    fixed = make_image(ref_array, spacing, direction, origin)

    meta = dict(reference_phase=np.int32(reference),
                demons_iterations=np.int32(iterations),
                demons_smoothing=np.float64(smoothing),
                has_inverse=np.bool_(compute_inverse))

    def up_to_date(path):
        if not path.is_file():
            return False
        try:
            with np.load(path, allow_pickle=False) as d:
                return (int(d["reference_phase"]) == reference
                        and int(d["demons_iterations"]) == int(iterations)
                        and abs(float(d["demons_smoothing"]) - float(smoothing)) < 1e-9
                        and (not compute_inverse or "inverse_displacement" in d))
        except Exception:  # noqa: BLE001
            return False

    for n, phase in enumerate(phases):
        ctl.check()
        ctl.progress(n, len(phases))
        out_path = grid_dir / f"Phase_{phase:02d}" / DISPLACEMENT_FILENAME

        if phase == reference:
            zero = np.zeros((*ref_array.shape, 3), dtype=np.float32)
            extra = {}
            if compute_inverse:
                extra = dict(inverse_displacement=zero.copy(),
                             inverse_magnitude=np.zeros(ref_array.shape, dtype=np.float32),
                             inverse_spacing=np.asarray(spacing),
                             inverse_direction=np.asarray(direction),
                             inverse_origin=np.asarray(origin))
            np.savez_compressed(out_path, displacement=zero,
                                magnitude=np.zeros(ref_array.shape, dtype=np.float32),
                                spacing=np.asarray(spacing), direction=np.asarray(direction),
                                origin=np.asarray(origin), **extra, **meta)
            ctl.log(f"Phase {phase:02d}: reference (zero displacement)")
            continue

        if skip_existing and up_to_date(out_path):
            ctl.log(f"Phase {phase:02d}: up to date, skipped")
            continue

        ctl.log(f"Registering reference phase {reference:02d} -> phase {phase:02d}")
        moving_data = load_phase(grid_dir, phase)
        moving_array = intensity(moving_data)
        m_spacing, m_direction, m_origin = geometry_from_coordinate_grids(
            moving_data["x"], moving_data["y"], moving_data["z"])
        moving = make_image(moving_array, m_spacing, m_direction, m_origin)

        field = demons_field(fixed, moving)
        magnitude = np.linalg.norm(field, axis=-1).astype(np.float32)
        arrays = dict(displacement=field, magnitude=magnitude,
                      spacing=np.asarray(spacing, dtype=np.float64),
                      direction=np.asarray(direction, dtype=np.float64),
                      origin=np.asarray(origin, dtype=np.float64))
        message = f"  forward max={float(np.nanmax(magnitude)):.2f} mm"

        if compute_inverse:
            # x_phase -> x_ED on the phase grid (the viewer negates it to show ED->phase)
            ctl.check()
            inverse_field = demons_field(moving, fixed)
            inverse_magnitude = np.linalg.norm(inverse_field, axis=-1).astype(np.float32)
            arrays.update(inverse_displacement=inverse_field, inverse_magnitude=inverse_magnitude,
                          inverse_spacing=np.asarray(m_spacing, dtype=np.float64),
                          inverse_direction=np.asarray(m_direction, dtype=np.float64),
                          inverse_origin=np.asarray(m_origin, dtype=np.float64))
            message += f", inverse max={float(np.nanmax(inverse_magnitude)):.2f} mm"

        np.savez_compressed(out_path, **arrays, **meta)
        ctl.log(f"  saved {out_path.name};{message}")

    ctl.progress(len(phases), len(phases))
    ctl.log("\nRegistration finished. Inspect the fields before interpreting them physiologically.")
    return {"reference": reference}


# ============================================================
# TAB
# ============================================================


class DisplacementTab(TaskTab):
    def __init__(self, ctx):
        super().__init__(
            ctx, "4  Compute displacement",
            "Demons registration of the end-diastolic (ED) volume to every other phase, using the "
            "DICOM intensities referenced by the segmentation files. Saves lv_displacement.npz "
            "beside each phase's lv_3d_grid.npz: a forward ED\u2192phase field on the ED grid and "
            "(optionally) an inverse phase\u2192ED field on the phase grid, in patient-coordinate mm.")
        self.result_combo = QComboBox()
        for key in RESULT_KEYS:
            self.result_combo.addItem(f"Slot {key}", key)
        self.result_combo.addItem("Both slots (A, then B)", "AB")
        self.form.addRow("Compute displacement for", self.result_combo)
        self.auto_check = QCheckBox("Detect ED automatically (largest LV cavity volume)")
        self.auto_check.setChecked(True)
        self.form.addRow(self.auto_check)
        self.ref_spin = QSpinBox()
        self.ref_spin.setRange(0, 999)
        self.ref_spin.setEnabled(False)
        self.auto_check.toggled.connect(lambda on: self.ref_spin.setEnabled(not on))
        self.form.addRow("Reference phase (if not automatic)", self.ref_spin)
        self.iter_spin = QSpinBox()
        self.iter_spin.setRange(1, 2000)
        self.iter_spin.setValue(80)
        self.form.addRow("Demons iterations", self.iter_spin)
        self.smooth_spin = QDoubleSpinBox()
        self.smooth_spin.setRange(0.1, 10.0)
        self.smooth_spin.setSingleStep(0.1)
        self.smooth_spin.setValue(1.0)
        self.form.addRow("Field smoothing (std dev, voxels)", self.smooth_spin)
        self.inverse_check = QCheckBox("Also compute inverse fields (needed to colour the actual phase mesh; doubles run time)")
        self.inverse_check.setChecked(True)
        self.form.addRow(self.inverse_check)
        self.skip_check = QCheckBox("Skip phases already computed with identical settings")
        self.skip_check.setChecked(True)
        self.form.addRow(self.skip_check)

    def make_job(self):
        keys = list(self.result_combo.currentData())  # "A", "B" or "AB"
        folders = []
        for key in keys:
            folder = self.ctx.result_dir(key)
            if not list_phases(folder):
                raise ValueError(f"No segmented phases found for slot {key} in:\n{folder}\n\n"
                                 "Run step 2 (Segment) first, or check the folders on the Setup tab.")
            folders.append((key, folder))
        settings = (None if self.auto_check.isChecked() else self.ref_spin.value(),
                    self.iter_spin.value(), self.smooth_spin.value(),
                    self.inverse_check.isChecked(), self.skip_check.isChecked())

        def job(ctl):
            summary = {}
            for key, folder in folders:
                ctl.check()
                if len(folders) > 1:
                    ctl.log(f"\n===== Slot {key} ({slot_name(self.ctx, key)}): {folder} =====")
                summary[key] = run_displacement(ctl, folder, *settings)
            return summary
        return job

    def after_success(self, result):
        self.ctx.grid_changed.emit()
