"""
Fat Cat's Heart - displacement (Demons registration)
============================================================
Registers the end-diastolic (ED) volume to every other phase using the DICOM intensities
referenced by the segmentation files, and saves lv_displacement.npz beside each phase's
lv_3d_grid.npz: a forward ED->phase field on the ED grid and (optionally) an inverse
phase->ED field on the phase grid, in patient-coordinate millimetres.

Needs SimpleITK.

Backend: run_displacement(ctl, ...)
GUI:     DisplacementTab (loaded by Main)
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

from html import escape

# shared code: Main registers itself under this name when run as a script
from Main import (
    DISPLACEMENT_FILENAME,
    NPZ_FILENAME,
    RESULT_KEYS,
    RV_DISPLACEMENT_FILENAME,
    RV_NPZ_FILENAME,
    TaskTab,
    calculate_voxel_spacing,
    detect_ed_phase,
    list_lv_phases,
    list_phases,
    list_rv_phases,
    load_rv_phase,
    smooth_cyclic,
    slot_name,
    stored_reference_phase,
)

from Reorganise import RICH_ROLE, RichComboBox, name_html  # drop-down that can colour one word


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

STRUCTURE_LV, STRUCTURE_RV, STRUCTURE_BOTH = "lv", "rv", "both"

# per structure: segmentation file, displacement file, phase lister, name for messages
STRUCTURE_FILES = {
    STRUCTURE_LV: (NPZ_FILENAME, DISPLACEMENT_FILENAME, list_lv_phases, "left-ventricle"),
    STRUCTURE_RV: (RV_NPZ_FILENAME, RV_DISPLACEMENT_FILENAME, list_rv_phases, "right-ventricle"),
}


def structures_of(choice):
    """('lv',), ('rv',) or ('lv', 'rv') for the choices 'lv', 'rv' and 'both'."""
    return {STRUCTURE_LV: (STRUCTURE_LV,), STRUCTURE_RV: (STRUCTURE_RV,),
            STRUCTURE_BOTH: (STRUCTURE_LV, STRUCTURE_RV)}[choice]


def load_geometry(grid_dir, phase, filename):
    """Coordinate grids and DICOM file list stored in one phase's segmentation file."""
    with np.load(Path(grid_dir) / f"Phase_{phase:02d}" / filename, allow_pickle=False) as data:
        return {"x": data["grid_x_mm"].copy(), "y": data["grid_y_mm"].copy(),
                "z": data["grid_z_mm"].copy(),
                "source_files": [str(f) for f in data["source_files"]]}


def detect_ed_phase_rv(grid_dir, phases):
    """ED from the right ventricle: the phase with the largest (cyclically smoothed) RV cavity."""
    first = load_geometry(grid_dir, phases[0], RV_NPZ_FILENAME)
    sx, sy, sz = calculate_voxel_spacing(first["x"], first["y"], first["z"])
    counts = []
    for phase in phases:
        rv = load_rv_phase(grid_dir, phase, None)
        counts.append(0 if rv is None else int(np.count_nonzero(rv["inner"])))
    volumes = np.asarray(counts, dtype=np.float64) * (sx * sy * sz)
    if not np.any(volumes > 0):
        raise RuntimeError("All RV cavity volumes are zero; check the segmentation.")
    smooth = smooth_cyclic(volumes)
    return int(phases[int(np.argmax(smooth))]), volumes, smooth


def run_displacement(ctl, grid_dir, reference, iterations, smoothing,
                     compute_inverse=True, skip_existing=True, structures=(STRUCTURE_LV,)):
    """Demons registration: ED (fixed) -> every other phase (moving), forward and inverse.
    Run for the left ventricle (lv_displacement.npz), the right ventricle (rv_displacement.npz)
    or both. The registration uses the whole image, so when both structures share the same
    images it is computed once per phase and written to both files."""
    import SimpleITK as sitk

    grid_dir = Path(grid_dir)
    structures = tuple(structures)
    phases_of = {}
    for structure in structures:
        _, _, lister, name = STRUCTURE_FILES[structure]
        phases_of[structure] = lister(grid_dir)
        if not phases_of[structure]:
            raise FileNotFoundError(
                f"No {name} phases in {grid_dir}. Run Segment ({structure.upper()}) first.")

    # One ED reference per structure: a typed phase applies to all of them; otherwise each
    # structure uses its own end-diastolic phase (LV: largest LV cavity, RV: largest RV cavity).
    refs = {}
    for structure in structures:
        if reference is not None:
            refs[structure] = int(reference)
            continue
        if structure == STRUCTURE_LV:
            refs[structure], volumes, smooth = detect_ed_phase(grid_dir, phases_of[structure])
        else:
            refs[structure], volumes, smooth = detect_ed_phase_rv(grid_dir, phases_of[structure])
        ctl.log(f"{structure.upper()} cavity volume by phase (mm^3):")
        for phase, volume, filtered in zip(phases_of[structure], volumes, smooth):
            marker = "  <-- AUTO ED" if phase == refs[structure] else ""
            ctl.log(f"  Phase {phase:02d}: {volume:,.1f} (smoothed {filtered:,.1f}){marker}")
    for structure in structures:
        if refs[structure] not in phases_of[structure]:
            raise ValueError(f"Reference phase {refs[structure]} is not available for the "
                             f"{STRUCTURE_FILES[structure][3]} result.")
        ctl.log(f"{structure.upper()} end-diastolic reference phase: {refs[structure]:02d}")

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

    def intensity(source_files):
        missing = [f for f in source_files if not Path(f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Source DICOM not found: {missing[0]} (+{len(missing) - 1} more). The "
                "segmentation files store absolute paths; keep the images where they were.")
        return normalize_mri(read_intensity_volume(source_files))

    # the reference (ED) volume of each structure; shared when both use the same images
    reference_of, intensity_cache = {}, {}
    for structure in structures:
        geometry = load_geometry(grid_dir, refs[structure], STRUCTURE_FILES[structure][0])
        key = tuple(geometry["source_files"])
        if key not in intensity_cache:
            intensity_cache[key] = intensity(geometry["source_files"])
        array = intensity_cache[key]
        spacing, direction, origin = geometry_from_coordinate_grids(
            geometry["x"], geometry["y"], geometry["z"])
        reference_of[structure] = {
            "key": key, "array": array, "spacing": spacing, "direction": direction,
            "origin": origin, "fixed": make_image(array, spacing, direction, origin)}

    def meta_of(structure):
        return dict(reference_phase=np.int32(refs[structure]),
                    demons_iterations=np.int32(iterations),
                    demons_smoothing=np.float64(smoothing),
                    has_inverse=np.bool_(compute_inverse))

    import hashlib

    file_hashes = {}

    def content_hash(path):
        """SHA-1 of a file's bytes (cached for this run): unlike a time stamp it does not change
        when the file is copied, synced or backed up."""
        if path not in file_hashes:
            digest = hashlib.sha1()
            try:
                with open(path, "rb") as handle:
                    for block in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(block)
            except OSError:
                digest.update(b"missing")
            file_hashes[path] = digest.hexdigest()
        return file_hashes[path]

    def signature(seg_file, phase, reference):
        """Fingerprint of the inputs: the segmentation files of the reference and of this phase.
        A re-segmentation changes it; copying the files does not."""
        digest = hashlib.sha1()
        for p in (reference, phase):
            digest.update(f"{p}|{content_hash(grid_dir / f'Phase_{p:02d}' / seg_file)}".encode())
        return "v2:" + digest.hexdigest()  # v2: content-based (v1 used time stamps)

    def stale_reason(path, reference, sig, ref):
        """None when the file is up to date, otherwise why it has to be computed again."""
        if not path.is_file():
            return "no file yet"
        try:
            with np.load(path, allow_pickle=False) as d:
                if "source_signature" not in d:
                    return "file made by an older version (no fingerprint)"
                if not str(d["source_signature"]).startswith("v2:"):
                    return "file made by the previous version (different fingerprint format)"
                if str(d["source_signature"]) != sig:
                    return "the segmentation changed since it was computed"
                if not (np.allclose(d["spacing"], ref["spacing"])
                        and np.allclose(d["origin"], ref["origin"])):
                    return "image grid differs from the stored one"
                if int(d["reference_phase"]) != reference:
                    return f"stored reference phase is {int(d['reference_phase']):02d}, now {reference:02d}"
                if int(d["demons_iterations"]) != int(iterations):
                    return "different number of iterations"
                if abs(float(d["demons_smoothing"]) - float(smoothing)) >= 1e-9:
                    return "different smoothing"
                if compute_inverse and "inverse_displacement" not in d:
                    return "inverse fields are missing"
        except Exception as error:  # noqa: BLE001
            return f"file could not be read ({error})"
        return None

    all_phases = sorted(set().union(*phases_of.values()))
    for n, phase in enumerate(all_phases):
        ctl.check()
        ctl.progress(n, len(all_phases))
        computed = {}  # registrations of this phase, shared by structures with the same images
        for structure in structures:
            if phase not in phases_of[structure]:
                continue
            seg_file, out_name, _, name = STRUCTURE_FILES[structure]
            tag = structure.upper()
            out_path = grid_dir / f"Phase_{phase:02d}" / out_name
            ref = reference_of[structure]
            reference = refs[structure]
            sig = signature(seg_file, phase, reference)
            meta = {**meta_of(structure), "source_signature": np.asarray(sig)}

            if phase == reference:
                shape = ref["array"].shape
                zero = np.zeros((*shape, 3), dtype=np.float32)
                extra = {}
                if compute_inverse:
                    extra = dict(inverse_displacement=zero.copy(),
                                 inverse_magnitude=np.zeros(shape, dtype=np.float32),
                                 inverse_spacing=np.asarray(ref["spacing"]),
                                 inverse_direction=np.asarray(ref["direction"]),
                                 inverse_origin=np.asarray(ref["origin"]))
                np.savez_compressed(out_path, displacement=zero,
                                    magnitude=np.zeros(shape, dtype=np.float32),
                                    spacing=np.asarray(ref["spacing"]),
                                    direction=np.asarray(ref["direction"]),
                                    origin=np.asarray(ref["origin"]), **extra, **meta)
                ctl.log(f"{tag} phase {phase:02d}: reference (zero displacement)")
                continue

            if skip_existing:
                reason = stale_reason(out_path, reference, sig, ref)
                if reason is None:
                    ctl.log(f"{tag} phase {phase:02d}: up to date, skipped")
                    continue
                ctl.log(f"{tag} phase {phase:02d}: computing again ({reason})")

            moving_geometry = load_geometry(grid_dir, phase, seg_file)
            cache_key = (ref["key"], tuple(moving_geometry["source_files"]))
            if cache_key in computed:
                arrays, message = computed[cache_key]
                np.savez_compressed(out_path, **arrays, **meta)
                ctl.log(f"{tag} phase {phase:02d}: same registration as the other structure, "
                        f"registration reused; saved {out_path.name}")
                continue

            ctl.log(f"Registering reference phase {reference:02d} -> phase {phase:02d} ({tag})")
            moving_key = tuple(moving_geometry["source_files"])
            if moving_key not in intensity_cache:
                intensity_cache[moving_key] = intensity(moving_geometry["source_files"])
            moving_array = intensity_cache[moving_key]
            m_spacing, m_direction, m_origin = geometry_from_coordinate_grids(
                moving_geometry["x"], moving_geometry["y"], moving_geometry["z"])
            moving = make_image(moving_array, m_spacing, m_direction, m_origin)

            field = demons_field(ref["fixed"], moving)
            magnitude = np.linalg.norm(field, axis=-1).astype(np.float32)
            arrays = dict(displacement=field, magnitude=magnitude,
                          spacing=np.asarray(ref["spacing"], dtype=np.float64),
                          direction=np.asarray(ref["direction"], dtype=np.float64),
                          origin=np.asarray(ref["origin"], dtype=np.float64))
            message = f"  forward max={float(np.nanmax(magnitude)):.2f} mm"

            if compute_inverse:
                # x_phase -> x_ED on the phase grid (the viewer negates it to show ED->phase)
                ctl.check()
                inverse_field = demons_field(moving, ref["fixed"])
                inverse_magnitude = np.linalg.norm(inverse_field, axis=-1).astype(np.float32)
                arrays.update(inverse_displacement=inverse_field,
                              inverse_magnitude=inverse_magnitude,
                              inverse_spacing=np.asarray(m_spacing, dtype=np.float64),
                              inverse_direction=np.asarray(m_direction, dtype=np.float64),
                              inverse_origin=np.asarray(m_origin, dtype=np.float64))
                message += f", inverse max={float(np.nanmax(inverse_magnitude)):.2f} mm"

            np.savez_compressed(out_path, **arrays, **meta)
            computed[cache_key] = (arrays, message)
            ctl.log(f"  saved {out_path.name};{message}")
        # (memory: only this phase's registrations are kept)

    ctl.progress(len(all_phases), len(all_phases))
    ctl.log("\nRegistration finished. Inspect the fields before interpreting them physiologically.")
    return {"reference": refs[structures[0]], "references": dict(refs)}


# ============================================================
# TAB
# ============================================================


def _red(text):
    """Bold dark-red rich text."""
    return f'<span style="color:#8b0000; font-weight:bold;">{escape(text)}</span>'


class DisplacementTab(TaskTab):
    ORANGE_SETTINGS = True  # orange Settings box, like Re-Organise and Segment

    def __init__(self, ctx):
        super().__init__(
            ctx, "Compute the CMRI Displacement Data",
            # rich text; div blocks (unlike p) add no spacing around the bullet list
            "<div>Computes displacement measures for:</div>"
            "<ul style=\"margin-top: 0px; margin-bottom: 0px;\">"
            "<li>A forward projection of the end-diastolic (ED) phase to the current phase field "
            "on the ED grid, and</li>"
            "<li>An inverse projection of the current phase to the ED phase on the current "
            "phase grid</li>"
            "</ul>"
            f"<div>all in patient mm coordinates. A {_red('lv_displacement.npz')} and "
            f"{_red('rv_displacement.npz')} for the LV and RV, respectively, are saved.</div>")
        self.result_combo = RichComboBox()
        for key in RESULT_KEYS:
            self.result_combo.addItem(slot_name(ctx, key), key)  # the names from the Setup tab
        self.result_combo.addItem("", "AB")  # "<name A> and <name B>", text set below
        self.form.addRow("Compute displacement for patient(s)", self.result_combo)
        self.structure_combo = QComboBox()  # independent choices, greyed out without their results
        self.structure_combo.addItem("Left ventricle (LV)", STRUCTURE_LV)
        self.structure_combo.addItem("Right ventricle (RV)", STRUCTURE_RV)
        self.structure_combo.addItem("LV and RV", STRUCTURE_BOTH)
        self.structure_combo.setToolTip(
            "Which result to compute displacement for. Greyed out when the selected patient has "
            "no segmentation (lv_3d_grid.npz / rv_3d_grid.npz) for it.")
        self.form.addRow("Structures", self.structure_combo)
        self.result_combo.currentIndexChanged.connect(self.update_structure_options)
        ctx.grid_changed.connect(self.update_slot_options)  # new segmentations / edited names
        ctx.fields_changed.connect(self.update_slot_options)
        self.auto_check = QCheckBox("Detect ED automatically (largest cavity volume)")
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
        iter_tip = ("How many update steps the Demons registration takes. Each step nudges the "
                    "ED image a little closer to the other phase.\n"
                    "More iterations: a closer match and larger movements can be recovered, "
                    "but the run takes longer.\n"
                    "Too few: the heart wall may not have moved far enough (displacement too small).\n"
                    "Typical: 50 - 200 (default 80).")
        self.iter_spin.setToolTip(iter_tip)
        self.form.addRow("Demons iterations", self.iter_spin)
        self.form.labelForField(self.iter_spin).setToolTip(iter_tip)
        self.smooth_spin = QDoubleSpinBox()
        self.smooth_spin.setRange(0.1, 10.0)
        self.smooth_spin.setSingleStep(0.1)
        self.smooth_spin.setValue(1.0)
        smooth_tip = ("How strongly the displacement field is blurred (Gaussian standard deviation, "
                      "in voxels) after each step, so that neighbouring points move together.\n"
                      "Larger: smoother, more physically plausible field, less noise, but small "
                      "local motion is smeared out.\n"
                      "Smaller: more detail, but noisier and less stable.\n"
                      "Typical: 1 - 3 (default 1.0).")
        self.smooth_spin.setToolTip(smooth_tip)
        self.form.addRow("Field smoothing (std dev, voxels)", self.smooth_spin)
        self.form.labelForField(self.smooth_spin).setToolTip(smooth_tip)
        self.inverse_check = QCheckBox("Also compute inverse fields (needed to colour the actual phase mesh; doubles run time)")
        self.inverse_check.setChecked(True)
        self.form.addRow(self.inverse_check)
        self.skip_check = QCheckBox("Skip phases already computed with identical settings")
        self.skip_check.setChecked(True)
        self.form.addRow(self.skip_check)
        self.update_slot_options()

    def _has(self, key, structure):
        """True when the patient's Results folder holds a segmentation of this structure."""
        folder = self.ctx.result_dir(key)
        if not str(folder).strip() or not Path(str(folder)).is_dir():
            return False
        lister = {STRUCTURE_LV: list_lv_phases, STRUCTURE_RV: list_rv_phases}[structure]
        return bool(lister(folder))

    def update_slot_options(self, *_):
        """Show the Setup-tab names, and grey out every patient without a segmentation."""
        usable = {key: self._has(key, STRUCTURE_LV) or self._has(key, STRUCTURE_RV)
                  for key in RESULT_KEYS}
        usable["AB"] = usable["A"] and usable["B"]
        names = {key: slot_name(self.ctx, key) for key in RESULT_KEYS}
        self.result_combo.setItemText(0, names["A"])
        self.result_combo.setItemText(1, names["B"])
        self.result_combo.setItemText(2, f"{names['A']} and {names['B']}")  # plain text
        self.result_combo.setItemData(0, name_html(names["A"]), RICH_ROLE)  # names: bold dark red
        self.result_combo.setItemData(1, name_html(names["B"]), RICH_ROLE)
        self.result_combo.setItemData(
            2, f"{name_html(names['A'])} and {name_html(names['B'])}", RICH_ROLE)
        self.result_combo.update()
        model = self.result_combo.model()
        keys = ("A", "B", "AB")
        for index, key in enumerate(keys):
            model.item(index).setEnabled(usable[key])
        if not usable[keys[self.result_combo.currentIndex()]]:
            for index, key in enumerate(keys):  # move off a greyed-out choice
                if usable[key]:
                    self.result_combo.setCurrentIndex(index)
                    break
        self.update_structure_options()

    def update_structure_options(self, *_):
        """Grey out LV / RV / LV and RV unless every selected patient has those results."""
        patients = list(self.result_combo.currentData() or "A")  # "A", "B" or "AB"
        has_lv = all(self._has(key, STRUCTURE_LV) for key in patients)
        has_rv = all(self._has(key, STRUCTURE_RV) for key in patients)
        usable = {STRUCTURE_LV: has_lv, STRUCTURE_RV: has_rv, STRUCTURE_BOTH: has_lv and has_rv}
        order = (STRUCTURE_LV, STRUCTURE_RV, STRUCTURE_BOTH)
        model = self.structure_combo.model()
        for index, structure in enumerate(order):
            model.item(index).setEnabled(usable[structure])
        if not usable[order[self.structure_combo.currentIndex()]]:
            for index, structure in enumerate(order):  # move off a greyed-out choice
                if usable[structure]:
                    self.structure_combo.setCurrentIndex(index)
                    break

    def make_job(self):
        keys = list(self.result_combo.currentData())  # "A", "B" or "AB"
        choice = self.structure_combo.currentData()
        structures = structures_of(choice)
        folders = []
        for key in keys:
            folder = self.ctx.result_dir(key)
            for structure in structures:
                if not self._has(key, structure):
                    _, _, _, name = STRUCTURE_FILES[structure]
                    raise ValueError(
                        f"No {name} phases found for {slot_name(self.ctx, key)} in:\n{folder}\n\n"
                        f"Run Segment ({structure.upper()}) first, or check the folders on the "
                        "Setup tab.")
            folders.append((key, folder))
        settings = (None if self.auto_check.isChecked() else self.ref_spin.value(),
                    self.iter_spin.value(), self.smooth_spin.value(),
                    self.inverse_check.isChecked(), self.skip_check.isChecked(), structures)

        def job(ctl):
            summary = {}
            for key, folder in folders:
                ctl.check()
                if len(folders) > 1:
                    ctl.log(f"\n===== {slot_name(self.ctx, key)}: {folder} =====")
                summary[key] = run_displacement(ctl, folder, *settings)
            return summary
        return job

    def after_success(self, result):
        self.ctx.grid_changed.emit()
