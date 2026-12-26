"""
Fat Cat's Heart - displacement (Demons registration)
============================================================
Registers the end-diastolic (ED) volume to every other phase, either on the DICOM intensities
referenced by the segmentation files (the default) or on distance maps made from the segmentation
itself (so the motion follows the outlines), and saves lv_displacement.npz beside each phase's
lv_3d_grid.npz: a forward ED->phase field on the ED grid and (optionally) an inverse
phase->ED field on the phase grid, in patient-coordinate millimetres.

Needs SimpleITK.

Backend: run_displacement(ctl, ...)
GUI:     DisplacementTab (loaded by Main)
"""

import json

import numpy as np
import pydicom

from pathlib import Path

from scipy.fft import dstn, idstn
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates

from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QToolTip,
    QVBoxLayout,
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
    load_phase,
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


REGISTER_IMAGE, REGISTER_SEGMENTATION = "image", "segmentation"
REGISTER_OUTLINE = "outline"
SOURCE_NAMES = {
    REGISTER_OUTLINE: "Contour polar mapping",
    REGISTER_SEGMENTATION: "Contour-based Demons",
    REGISTER_IMAGE: "Intensity-based Demons",
}
SEG_CLIP_MM = 15.0  # distance maps are cut off this far from the outlines

# --- "Contour polar mapping" (no registration): the movement is taken straight from the outlines ---
OUTLINE_ANGLES = 90          # directions around the cavity in every slice
OUTLINE_SMOOTH_BINS = 1.5    # the radius around the cavity is smoothed over this many directions
OUTLINE_MIN_RADIUS_MM = 2.0  # a cavity smaller than this (equivalent radius) counts as "no outline"
OUTLINE_FADE_MM = 15.0       # outside the heart the movement fades away over about this distance
OUTLINE_MIN_WALL_MM = 1.5    # thinner than this at ED: no wall in that direction


DISTANCE_VERSION = 6     # 2: masks extended past the cut ends; 3: map that shows the wall thickness; 4: Demons correction limited by a folding/overlap check; 5: diffeomorphic Demons; 6: rough start also for the RV


def extend_cut_ends(mask, z_first, z_last, pad):
    """The mask with its end slices repeated `pad` slices beyond z_first and z_last (array axis 0).
    The segmentation simply stops at the first and last slice of the stack; without this the distance
    map sees a flat cut face there, which moves when the base moves through the plane and drags Demons
    along. Returns the longer array (pad extra slices on each side of the original)."""
    n = mask.shape[0]
    longer = np.zeros((n + 2 * pad,) + mask.shape[1:], dtype=bool)
    longer[pad:pad + n] = mask
    if mask[z_first].any():
        longer[pad + z_first - pad:pad + z_first] = mask[z_first]
    if mask[z_last].any():
        longer[pad + z_last + 1:pad + z_last + 1 + pad] = mask[z_last]
    return longer


def distance_map_volume(outer, inner, spacing_xyz, clip_mm=SEG_CLIP_MM):
    """Registration image made from a segmentation. Two signed distances (mm, negative inside) are
    combined: d_in to the cavity outline and d_out to the outer outline, each cut at a clip distance.

        T = d_in + max(d_in, 0) - 0.5 * max(d_out, 0)

    Along a line from the cavity centre outwards T rises with slope 1 in the cavity, 2 in the wall
    and 1.5 just outside it, so BOTH outlines are kinks and the value at the outer outline is twice
    the wall thickness. (The plain sum d_in + d_out is a straight ramp 2*rho - r_in - r_out: it
    only shows where the middle of the wall is, and Demons then has nothing that fixes the
    thickness, which gave wild radial strain.) The map changes smoothly everywhere near the heart,
    also inside the cavity and across the wall, so Demons has a slope to follow where a grey-value
    image is flat. A result without a wall (outer = cavity) gives the cavity distance alone.
    The result is divided by 2 * clip_mm."""
    inner = np.asarray(inner, dtype=bool)
    outer = np.asarray(outer, dtype=bool) | inner
    if not outer.any():
        raise ValueError("the segmentation is empty in this phase")
    sampling = (float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0]))  # array order z, y, x
    pad = int(np.ceil(2.0 * clip_mm / max(sampling[0], 1e-6))) + 1
    occupied = np.flatnonzero((outer | inner).any(axis=(1, 2)))
    z_first, z_last = int(occupied[0]), int(occupied[-1])

    def signed(mask, low, high):
        if not mask.any():
            return np.full(mask.shape, high, dtype=np.float32)
        longer = extend_cut_ends(mask, z_first, z_last, pad)     # no artificial face at the ends
        outside = distance_transform_edt(~longer, sampling=sampling)
        inside = distance_transform_edt(longer, sampling=sampling)
        both = np.clip(outside - inside, low, high).astype(np.float32)
        return both[pad:pad + mask.shape[0]]

    d_in = signed(inner, -clip_mm, 2.0 * clip_mm)
    d_out = signed(outer, -clip_mm, clip_mm)
    total = d_in + np.maximum(d_in, 0.0) - 0.5 * np.maximum(d_out, 0.0)
    total = gaussian_filter(total, sigma=1.0, mode="nearest")
    return (total / (2.0 * clip_mm)).astype(np.float32)


def segmentation_masks(grid_dir, phase, structure):
    """(outer, inner) boolean volumes of one structure in one phase."""
    if structure == STRUCTURE_RV:
        rv = load_rv_phase(grid_dir, phase, None)
        if rv is None:
            raise ValueError(f"no right-ventricle segmentation in phase {phase:02d}")
        return rv["outer"], rv["inner"]
    data = load_phase(grid_dir, phase)
    return data["outer"], data["inner"]


def _ray_radii(mask, centre_xy, sx, sy, angles):
    """Distance (mm) from centre_xy (mm) to the outline of a 2D mask in each direction: the
    outermost point of the mask along the ray, found to sub-pixel accuracy."""
    smooth = gaussian_filter(np.asarray(mask, dtype=np.float32), 0.8)
    rows, cols = np.nonzero(mask)
    cx, cy = centre_xy
    reach = float(np.max(np.hypot(cols * sx - cx, rows * sy - cy))) if rows.size else 0.0
    step = 0.5 * min(sx, sy)
    rho = np.arange(int(reach / step) + 3) * step
    ii = (cx + np.cos(angles)[:, None] * rho[None, :]) / sx
    jj = (cy + np.sin(angles)[:, None] * rho[None, :]) / sy
    values = map_coordinates(smooth, [jj, ii], order=1, mode="constant", cval=0.0)
    inside = values >= 0.5
    n = rho.size
    last = n - 1 - np.argmax(inside[:, ::-1], axis=1)
    last = np.minimum(last, n - 2)
    a = values[np.arange(angles.size), last]
    b = values[np.arange(angles.size), last + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = np.where(a > b, (a - 0.5) / (a - b), 0.0)
    radius = (last + np.clip(fraction, 0.0, 1.0)) * step
    return np.where(inside.any(axis=1), radius, 0.0)


def outline_motion(ed_inner, ed_outer, ph_inner, ph_outer, sx, sy, sz, angles=OUTLINE_ANGLES):
    """Movement of the cavity outline between ED and one phase, slice by slice.
    In every slice that has a cavity in both phases the outline is followed direction by direction
    (from the centre of the cavity). Slices without a cavity in one of the phases (the base and the
    apex at end-systole) are filled in from the nearest slices that have one.
    Returns a dict of per-slice arrays: c_ed, c_ph (centres, mm), and for the cavity (i) and the outer
    outline (o) the radii r{i,o}_ed, r{i,o}_ph (mm, per direction), weight (fading outside the
    heart), used (slice has an outline in both phases) and n_wall (directions with a wall)."""
    ed_inner, ed_outer = np.asarray(ed_inner, bool), np.asarray(ed_outer, bool) | np.asarray(ed_inner, bool)
    ph_inner, ph_outer = np.asarray(ph_inner, bool), np.asarray(ph_outer, bool) | np.asarray(ph_inner, bool)
    if ed_inner.shape != ph_inner.shape:
        raise ValueError("the ED and phase segmentations have different grids")
    nz = ed_inner.shape[0]
    theta = np.arange(angles) * (2.0 * np.pi / angles)
    min_area = np.pi * OUTLINE_MIN_RADIUS_MM ** 2

    def present(mask):
        return np.array([m.sum() * sx * sy >= min_area for m in mask])

    ed_has, ph_has = present(ed_inner), present(ph_inner)
    used = ed_has & ph_has
    if not used.any():
        raise ValueError("no slice has a cavity outline in both the reference phase and this phase")

    def centre(mask):
        rows, cols = np.nonzero(mask)
        return np.array([cols.mean() * sx, rows.mean() * sy])

    def smooth(a):
        return gaussian_filter1d(a, OUTLINE_SMOOTH_BINS, mode="wrap")

    features = np.full((nz, 4 + 4 * angles), np.nan)
    wall_dirs = np.zeros(nz, dtype=int)
    for k in np.nonzero(used)[0]:
        c0, cp = centre(ed_inner[k]), centre(ph_inner[k])
        ri0 = smooth(_ray_radii(ed_inner[k], c0, sx, sy, theta))
        ro0 = smooth(_ray_radii(ed_outer[k], c0, sx, sy, theta))
        rip = smooth(_ray_radii(ph_inner[k], cp, sx, sy, theta))
        rop = smooth(_ray_radii(ph_outer[k], cp, sx, sy, theta))
        ri0, rip = np.maximum(ri0, 0.5), np.maximum(rip, 0.5)
        wall = (ro0 - ri0 >= OUTLINE_MIN_WALL_MM) & (rop - rip >= 0.5 * OUTLINE_MIN_WALL_MM)
        ro0, rop = np.where(wall, ro0, ri0), np.where(wall, rop, rip)   # no wall here: only the cavity moves
        wall_dirs[k] = int(wall.sum())
        features[k] = np.concatenate([c0, cp, ri0, ro0, rip, rop])
    valid = np.nonzero(used)[0]
    for column in range(features.shape[1]):                             # fill in the other slices
        features[:, column] = np.interp(np.arange(nz), valid, features[valid, column])

    # outside the slices that hold the ED cavity the movement fades away
    heart = np.nonzero(ed_has)[0]
    weight = np.ones(nz)
    for k in range(nz):
        if k < heart.min() or k > heart.max():
            gap = (heart.min() - k) if k < heart.min() else (k - heart.max())
            weight[k] = max(0.0, 1.0 - gap * sz / OUTLINE_FADE_MM)
    a = angles
    return {"c_ed": features[:, 0:2], "c_ph": features[:, 2:4],
            "ri_ed": features[:, 4:4 + a], "ro_ed": features[:, 4 + a:4 + 2 * a],
            "ri_ph": features[:, 4 + 2 * a:4 + 3 * a], "ro_ph": features[:, 4 + 3 * a:4 + 4 * a],
            "weight": weight, "used": used, "n_wall": wall_dirs, "angles": angles}


def outline_displacement(motion, shape, sx, sy, direction, inverse=False):
    """Displacement field (z, y, x, 3; mm, patient axes) from outline_motion. Forward (default): on
    the ED grid, ED -> phase. inverse=True: on the phase grid, phase -> ED (the exact inverse).
    A point keeps its direction from the centre of the cavity; its distance is stretched so that the
    cavity outline goes onto the cavity outline of the other phase and the outer outline onto the outer
    outline (in between the wall is stretched evenly, outside it moves along with the outer outline and
    the movement fades away). There is no movement across slices."""
    nz, ny, nx = shape
    D = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    a = motion["angles"]
    src, dst = ("ph", "ed") if inverse else ("ed", "ph")
    X = (np.arange(nx) * sx)[None, :]
    Y = (np.arange(ny) * sy)[:, None]
    field = np.zeros((nz, ny, nx, 3), dtype=np.float32)
    for k in range(nz):
        weight = float(motion["weight"][k])
        if weight <= 0.0:
            continue
        cf, ct = motion["c_" + src][k], motion["c_" + dst][k]
        dx, dy = X - cf[0], Y - cf[1]
        rho = np.hypot(dx, dy)
        t = (np.arctan2(dy, dx) % (2.0 * np.pi)) * (a / (2.0 * np.pi))
        i0 = np.floor(t).astype(int) % a
        i1 = (i0 + 1) % a
        f = t - np.floor(t)

        def around(values):
            return values[i0] * (1.0 - f) + values[i1] * f

        ri_f, ro_f = around(motion["ri_" + src][k]), around(motion["ro_" + src][k])
        ri_t, ro_t = around(motion["ri_" + dst][k]), around(motion["ro_" + dst][k])
        thick = ro_f - ri_f
        wall = np.where(thick > 1e-6, ri_t + (rho - ri_f) * (ro_t - ri_t) / np.maximum(thick, 1e-6), 0.0)
        new = np.where(rho <= ri_f, rho * ri_t / ri_f,
                       np.where(rho <= ro_f, wall, rho - ro_f + ro_t))
        move = new - rho                                                  # along the ray, mm
        fade = np.exp(-(np.maximum(rho - ro_f, 0.0) / OUTLINE_FADE_MM) ** 2) * weight
        with np.errstate(divide="ignore", invalid="ignore"):
            ux = np.where(rho > 0, dx / rho, 0.0) * move + (ct[0] - cf[0])
            uy = np.where(rho > 0, dy / rho, 0.0) * move + (ct[1] - cf[1])
        ux, uy = ux * fade, uy * fade
        field[k] = (ux[..., None] * D[:, 0] + uy[..., None] * D[:, 1]).astype(np.float32)
    return field


JACOBIAN_EDGES = np.linspace(0.0, 2.0, 41)     # bins of the volume-change histogram of the wall (det of the field)


def registration_quality(field, ed_masks, phase_masks, spacing, direction, margin=4):
    """How well does a forward displacement field (ED -> phase, mm, array z, y, x, 3) fit the two
    segmentations? The phase masks are pulled back onto the ED grid with the field, phase(x + u(x)),
    and compared with the ED masks. Masks are (outer, inner) pairs. Returns a dict:
      dice_cavity, dice_outer : overlap (1 = perfect) of the ED mask and the pulled-back phase mask
      folded_pct              : share of the ED heart voxels where the field folds (Jacobian <= 0)
      max_shift_mm            : largest displacement inside the ED heart
    Only the box around the ED heart is evaluated."""
    ed_inner = np.asarray(ed_masks[1], bool)
    ed_outer = np.asarray(ed_masks[0], bool) | ed_inner
    ph_inner = np.asarray(phase_masks[1], bool)
    ph_outer = np.asarray(phase_masks[0], bool) | ph_inner
    heart = np.argwhere(ed_outer)
    if not len(heart):
        return dict(dice_cavity=float("nan"), dice_outer=float("nan"), folded_pct=0.0, max_shift_mm=0.0)
    low = np.maximum(heart.min(axis=0) - margin, 0)
    high = np.minimum(heart.max(axis=0) + margin + 1, ed_outer.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
    u = np.asarray(field, dtype=np.float64)[box]
    index_to_physical = (np.asarray(direction, dtype=np.float64).reshape(3, 3)
                         @ np.diag(np.asarray(spacing, dtype=np.float64)))
    u_index = u @ np.linalg.inv(index_to_physical).T                       # shifts along image axes (i, j, k)
    grids = np.meshgrid(*[np.arange(a, b, dtype=np.float64) for a, b in zip(low, high)], indexing="ij")
    coords = np.stack([grids[0] + u_index[..., 2], grids[1] + u_index[..., 1], grids[2] + u_index[..., 0]])

    def pulled(mask):
        return map_coordinates(mask.astype(np.float32), coords, order=1, mode="nearest") > 0.5

    def dice(a, b):
        total = int(a.sum()) + int(b.sum())
        return float(2.0 * np.logical_and(a, b).sum() / total) if total else float("nan")

    heart_box = ed_outer[box]
    jacobian = np.empty(u.shape[:3] + (3, 3))
    for component in range(3):                       # u_index[..., component] = shift along image axis `component`
        d_k, d_j, d_i = np.gradient(u_index[..., component])
        jacobian[..., component, 0], jacobian[..., component, 1], jacobian[..., component, 2] = d_i, d_j, d_k
    det = np.linalg.det(jacobian + np.eye(3))
    wall_box = (ed_outer & ~ed_inner)[box]
    wall_volume_change = float(100.0 * (np.median(det[wall_box]) - 1.0)) if wall_box.any() else 0.0
    if wall_box.any():       # how the volume change is spread over the wall voxels (det = 1: no change)
        wall_hist = np.histogram(np.clip(det[wall_box], 0.0, 2.0 - 1e-9), bins=JACOBIAN_EDGES)[0]
    else:
        wall_hist = np.zeros(len(JACOBIAN_EDGES) - 1, dtype=int)
    shift = np.linalg.norm(u, axis=-1)
    shift_in_heart = np.where(heart_box, shift, 0.0)
    folded_voxels = (det <= 0.0) & heart_box
    per_slice = folded_voxels.sum(axis=(1, 2))
    return dict(dice_cavity=dice(ed_inner[box], pulled(ph_inner)),
                dice_outer=dice(heart_box, pulled(ph_outer)),
                folded_pct=float(100.0 * np.count_nonzero(folded_voxels) / max(int(heart_box.sum()), 1)),
                max_shift_mm=float(shift_in_heart.max()) if shift.size else 0.0,
                wall_volume_change_pct=wall_volume_change,
                wall_det_hist=[int(v) for v in wall_hist],
                shift_slice=int(np.unravel_index(np.argmax(shift_in_heart), shift_in_heart.shape)[0] + low[0]) if shift.size else 0,
                folded_slice=int(np.argmax(per_slice) + low[0]) if per_slice.size else 0)


MAX_FOLDED_PCT = 0.2          # share of heart voxels where a Demons field may fold
CORRECTION_SCALES = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.08)


def safe_blend(base, field, fixed_masks, moving_masks, spacing, direction):
    """Use as much of the Demons correction as the segmentations allow.

    base: the starting field (the contour polar mapping) or None; field: what Demons returned.
    The result is base + t * (field - base) for the largest t in CORRECTION_SCALES (then 0 with a
    base) whose field folds in at most MAX_FOLDED_PCT of the heart and, when there is a base, fits the
    two segmentations (overlap) no worse than the base by more than 0.01. Returns (field, t).
    Demons on thick slices can fold the field or undo a good start; this keeps the result at least as
    good as the start, and without a start it only shrinks a folding field."""
    field = np.asarray(field, dtype=np.float32)
    start = np.zeros_like(field) if base is None else np.asarray(base, dtype=np.float32)
    delta = field - start
    reference = None if base is None else registration_quality(
        start, fixed_masks, moving_masks, spacing, direction)
    for t in CORRECTION_SCALES:
        trial = start + np.float32(t) * delta if t < 1.0 else field
        q = registration_quality(trial, fixed_masks, moving_masks, spacing, direction)
        fits = reference is None or (q["dice_cavity"] >= reference["dice_cavity"] - 0.01
                                     and q["dice_outer"] >= reference["dice_outer"] - 0.01)
        if q["folded_pct"] <= MAX_FOLDED_PCT and fits:
            return trial, t
    if base is None:
        return start + np.float32(CORRECTION_SCALES[-1]) * delta, CORRECTION_SCALES[-1]
    return start, 0.0


def _index_shifts(field, spacing, direction):
    """Displacement (patient mm, ... x 3) -> shifts in voxels along the image axes (i, j, k) and the matrix
    that converts back (patient mm = shifts @ matrix.T)."""
    matrix = (np.asarray(direction, dtype=np.float64).reshape(3, 3)
              @ np.diag(np.asarray(spacing, dtype=np.float64)))
    return np.asarray(field, dtype=np.float64) @ np.linalg.inv(matrix).T, matrix


def _jacobian_det(shifts):
    """det(I + grad u) of a field given as voxel shifts (array z, y, x, components i, j, k)."""
    jacobian = np.empty(shifts.shape[:3] + (3, 3))
    for component in range(3):
        d_k, d_j, d_i = np.gradient(shifts[..., component])
        jacobian[..., component, 0], jacobian[..., component, 1], jacobian[..., component, 2] = d_i, d_j, d_k
    return np.linalg.det(jacobian + np.eye(3))


def _poisson_dirichlet(source, steps):
    """Solve laplace(phi) = source with phi = 0 on the box edge (steps: voxel size along array axes)."""
    spectrum = dstn(source, type=2, norm="ortho")
    eigen = 0.0
    for axis, h in enumerate(steps):
        n = source.shape[axis]
        k = np.arange(1, n + 1, dtype=np.float64)
        shape = [1, 1, 1]
        shape[axis] = n
        eigen = eigen - (4.0 / (h * h)) * np.sin(np.pi * k / (2.0 * n)).reshape(shape) ** 2
    return idstn(spectrum / eigen, type=3, norm="ortho")


def make_wall_volume_constant(field, fixed_masks, spacing, direction, iterations=30, relax=0.5, margin=6,
                              tolerance=0.01):
    """Correct a forward displacement field so that the wall keeps its volume (the heart muscle is nearly
    incompressible: a ring that shortens around must thicken).

    In the wall (outer minus cavity of the fixed phase) the volume change of the field is J = det(I + grad u).
    Wanted: J = 1. Every round adds a small extra displacement d = grad(phi) with laplace(phi) = -ln(J)
    inside the wall (so that div d cancels the volume change there), phi = 0 at the edge of a box
    around the heart. The cavity is not constrained, so the wall can thicken into it. Returns
    (new field, median wall volume change in % before, after)."""
    outer = np.asarray(fixed_masks[0], bool) | np.asarray(fixed_masks[1], bool)
    wall = outer & ~np.asarray(fixed_masks[1], bool)
    field = np.asarray(field, dtype=np.float32)
    if not wall.any():
        return field, 0.0, 0.0
    heart = np.argwhere(outer)
    low = np.maximum(heart.min(axis=0) - margin, 0)
    high = np.minimum(heart.max(axis=0) + margin + 1, outer.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
    shifts, matrix = _index_shifts(field[box], spacing, direction)
    wall_box = wall[box]
    # the heart often reaches the first and last slice: continue the stack by repeating its end slices,
    # so that the "zero at the box edge" condition does not sit on the heart
    pad = 4
    shifts = np.pad(shifts, ((pad, pad), (pad, pad), (pad, pad), (0, 0)), mode="edge")
    wall_box = np.pad(wall_box, pad, mode="edge")
    weight = np.clip(gaussian_filter(wall_box.astype(np.float64), 1.0, mode="nearest") * 1.5, 0.0, 1.0)
    steps = (float(spacing[2]), float(spacing[1]), float(spacing[0]))          # array axes k, j, i
    before = 100.0 * (float(np.median(_jacobian_det(shifts)[wall_box])) - 1.0)
    best, best_score, since_best = shifts, float("inf"), 0

    def score(det):
        """How far the wall is from J = 1: the average log volume change plus a little for its spread."""
        values = np.log(np.clip(det[wall_box], 0.3, 3.0))
        return abs(float(values.mean())) + 0.2 * float(np.abs(values - values.mean()).mean())

    for _ in range(int(iterations)):
        det = _jacobian_det(shifts)
        current = score(det)
        if current < best_score - 1e-4:
            best, best_score, since_best = shifts, current, 0
        else:
            since_best += 1
            if since_best >= 3:
                break
        if abs(np.median(det[wall_box]) - 1.0) < tolerance and current < 0.05:
            break
        source = -weight * np.log(np.clip(det, 0.3, 3.0))
        phi = _poisson_dirichlet(source, steps)
        d_k, d_j, d_i = np.gradient(phi)
        extra = np.stack([relax * d_i / steps[2] ** 2, relax * d_j / steps[1] ** 2,
                          relax * d_k / steps[0] ** 2], axis=-1)           # small movement d (voxels, i j k)
        # new map = old map after d: u_new(x) = d(x) + u_old(x + d(x)), so J_new = J_old(x + d) * J_d
        # (the volume change of the cavity side is kept, d only has to repair the wall)
        grid = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shifts.shape[:3]], indexing="ij")
        at = [grid[0] + extra[..., 2], grid[1] + extra[..., 1], grid[2] + extra[..., 0]]
        shifts = extra + np.stack([map_coordinates(shifts[..., c], at, order=1, mode="nearest")
                                   for c in range(3)], axis=-1)
    if score(_jacobian_det(shifts)) < best_score:
        best = shifts
    shifts = best
    after = 100.0 * (float(np.median(_jacobian_det(shifts)[wall_box])) - 1.0)
    out = field.copy()
    inner_part = shifts[pad:-pad, pad:-pad, pad:-pad]
    out[box] = (inner_part @ matrix.T).astype(np.float32)
    return out, before, after


VOLUME_SCALES = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.2, 0.1, 0.05)


def enforce_wall_volume(field, fixed_masks, moving_masks, spacing, direction, max_overlap_loss=None):
    """make_wall_volume_constant, then as much of it as is allowed (a soft constraint): the largest share t
    of the correction for which the field folds in at most MAX_FOLDED_PCT of the heart (or no more than
    before) AND, when max_overlap_loss is given, neither the cavity overlap nor the wall+cavity overlap with
    the segmentation falls by more than max_overlap_loss (Dice). Returns (field, info); info holds t,
    the wall volume change before/after (%), the quality dicts before/after and why the full correction
    was refused ('folding', 'overlap' or None)."""
    corrected, before, after = make_wall_volume_constant(field, fixed_masks, spacing, direction)
    original = np.asarray(field, dtype=np.float32)
    delta = corrected - original
    q0 = registration_quality(original, fixed_masks, moving_masks, spacing, direction)
    limit = max(MAX_FOLDED_PCT, q0["folded_pct"])
    reason = None
    for t in VOLUME_SCALES:
        trial = original + np.float32(t) * delta if t < 1.0 else corrected
        q = registration_quality(trial, fixed_masks, moving_masks, spacing, direction)
        folds_ok = q["folded_pct"] <= limit
        overlap_ok = max_overlap_loss is None or all(
            not (q[k] < q0[k] - max_overlap_loss) for k in ("dice_cavity", "dice_outer"))
        if folds_ok and overlap_ok:
            return trial, dict(t=t, before_pct=q0.get("wall_volume_change_pct", before),
                               after_pct=q.get("wall_volume_change_pct", after), q_before=q0, q_after=q,
                               limited_by=reason)
        if t == VOLUME_SCALES[0]:
            reason = "folding" if not folds_ok else "overlap"
    return original, dict(t=0.0, before_pct=q0.get("wall_volume_change_pct", before),
                          after_pct=q0.get("wall_volume_change_pct", before), q_before=q0, q_after=q0,
                          limited_by=reason)


def mask_volume_table(grid_dir, phases, structure):
    """Volume (mm^3) of the wall and of the cavity of the segmentation in every phase: two arrays."""
    first = load_geometry(grid_dir, phases[0], STRUCTURE_FILES[structure][0])
    sx, sy, sz = calculate_voxel_spacing(first["x"], first["y"], first["z"])
    voxel = float(sx) * float(sy) * float(sz)
    wall, cavity = [], []
    for phase in phases:
        outer, inner = segmentation_masks(grid_dir, phase, structure)
        inner = np.asarray(inner, bool)
        wall.append(float(np.count_nonzero((np.asarray(outer, bool) | inner) & ~inner)) * voxel)
        cavity.append(float(np.count_nonzero(inner)) * voxel)
    return np.asarray(wall), np.asarray(cavity)


def quality_text(q, before=None):
    """One log line for registration_quality(); `before` = the same for the starting field."""
    text = (f"  check: cavity overlap {q['dice_cavity']:.3f}, wall+cavity overlap {q['dice_outer']:.3f}, "
            f"folded {q['folded_pct']:.2f} % of the heart (most in slice {q.get('folded_slice', 0)}), "
            f"largest shift {q['max_shift_mm']:.1f} mm (slice {q.get('shift_slice', 0)}), "
            f"wall volume change {q.get('wall_volume_change_pct', 0.0):+.0f} %")
    if before is not None:
        text += (f"  [polar start: cavity {before['dice_cavity']:.3f}, outer {before['dice_outer']:.3f}, "
                 f"folded {before['folded_pct']:.2f} %]")
    return text


def _voxel_points(shape, spacing, direction, origin):
    """Physical coordinates (mm, x y z) of every voxel of a grid (array z, y, x): (z, y, x, 3)."""
    k, j, i = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij")
    index = np.stack([i, j, k], axis=-1) * np.asarray(spacing, dtype=np.float64)
    return np.asarray(origin, dtype=np.float64) + index @ np.asarray(direction, dtype=np.float64).reshape(3, 3).T


def _spd_power(matrix, power):
    values, vectors = np.linalg.eigh(matrix)
    values = np.clip(values, 1e-6, None)
    return (vectors * values ** power) @ vectors.T


def moment_displacement(ed_mask, phase_mask, spacing, direction, origin, inverse=False):
    """A rough forward (ED -> phase) displacement field for any structure, also the right ventricle.
    The mask of each phase is treated as an ellipsoid (its centre and its covariance); the field moves
    the ED ellipsoid onto the phase ellipsoid: x' = c_phase + A (x - c_ED), A = S_phase^(1/2) S_ED^(-1/2)
    (a stretch along the principal axes, no rotation). It carries the overall change of size and
    position, so Demons only has to find the shape detail. Needs a mask in both phases, otherwise zero.
    inverse=True gives the phase -> ED field (the same maths with the roles swapped)."""
    ed_mask, phase_mask = np.asarray(ed_mask, bool), np.asarray(phase_mask, bool)
    shape = ed_mask.shape
    if not (ed_mask.any() and phase_mask.any()):
        return np.zeros((*shape, 3), dtype=np.float32)
    points = _voxel_points(shape, spacing, direction, origin)

    def moments(mask):
        p = points[mask]
        centre = p.mean(axis=0)
        return centre, np.cov((p - centre).T)

    c_from, s_from = moments(ed_mask if not inverse else phase_mask)
    c_to, s_to = moments(phase_mask if not inverse else ed_mask)
    stretch = _spd_power(s_to, 0.5) @ _spd_power(s_from, -0.5)
    moved = c_to + (points - c_from) @ stretch.T
    return (moved - points).astype(np.float32)


def run_displacement(ctl, grid_dir, reference, iterations, smoothing,
                     compute_inverse=True, skip_existing=True, structures=(STRUCTURE_LV,),
                     register_on=REGISTER_IMAGE, start_from_outline=False, diffeomorphic=True,
                     keep_wall_volume=False, max_overlap_loss=0.05):
    """Demons registration: ED (fixed) -> every other phase (moving), forward and inverse.
    Run for the left ventricle (lv_displacement.npz), the right ventricle (rv_displacement.npz)
    or both. The registration uses the whole image, so when both structures share the same
    images it is computed once per phase and written to both files.

    register_on: REGISTER_IMAGE (grey values of the DICOM images), REGISTER_SEGMENTATION
    (distance maps of the saved segmentation) or REGISTER_OUTLINE (no registration: the movement is
    taken straight from the cavity outlines, slice by slice; left ventricle only). The last two need no
    DICOM files.

    start_from_outline: with REGISTER_SEGMENTATION and the left ventricle, Demons does not start from
    zero movement but from the Contour polar mapping field and only refines it. Large deformations
    (deep systole) are then much less likely to end in a wrong solution.

    diffeomorphic: use SimpleITK's DiffeomorphicDemonsRegistrationFilter (the field is built from
    small exponentials of a velocity field, so it cannot fold) instead of the classic Demons filter.
    Falls back to the classic filter, with a note in the log, if SimpleITK does not offer it."""
    if register_on not in (REGISTER_IMAGE, REGISTER_SEGMENTATION, REGISTER_OUTLINE):
        raise ValueError(f"Unknown registration source: {register_on!r}")
    by_outline = register_on == REGISTER_OUTLINE
    by_segmentation = register_on in (REGISTER_SEGMENTATION, REGISTER_OUTLINE)
    if by_outline and tuple(structures) != (STRUCTURE_LV,):
        raise ValueError("'Contour polar mapping' is only available for the left ventricle (the right "
                         "ventricle is not a round cavity around one centre). Choose LV, or register "
                         "the right ventricle on the image or the segmentation.")
    sitk = None
    if not by_outline:
        import SimpleITK as sitk  # noqa: PLC0415 - only the registrations need it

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

    ctl.log(f"Displacement.py version {DISTANCE_VERSION}, loaded from {Path(__file__).resolve()}")
    volume_text = "yes" if keep_wall_volume else "NO"
    if keep_wall_volume and max_overlap_loss is not None:
        volume_text += f" (largest overlap loss allowed {float(max_overlap_loss):.2f})"
    ctl.log(f"Settings: {SOURCE_NAMES[register_on]}"
            + ("" if by_outline else
               f"; start from a rough field: {'yes' if (start_from_outline and register_on == REGISTER_SEGMENTATION) else 'NO'}"
               f"; diffeomorphic: {'yes' if diffeomorphic else 'NO'}"
               f"; wall volume kept constant: {volume_text}"
               f"; iterations {int(iterations)}, smoothing {float(smoothing):g}"))

    for structure in structures:                       # the wall volume of the segmentation itself
        try:
            wall_mm3, _cavity = mask_volume_table(grid_dir, phases_of[structure], structure)
            if wall_mm3.max() > 0:
                ref_index = phases_of[structure].index(refs[structure])
                ctl.log(f"{structure.upper()} wall volume of the segmentation by phase (mm^3, % of the ED value):")
                for phase, value in zip(phases_of[structure], wall_mm3):
                    ctl.log(f"  Phase {phase:02d}: {value:,.1f} ({100.0 * value / max(wall_mm3[ref_index], 1e-9):.0f} %)")
                ctl.log("  (a muscle volume that changes a lot between phases means the wall segmentation is not "
                        "consistent, or that muscle moves through the slices)")
        except Exception as error:  # noqa: BLE001
            ctl.log(f"  wall volume table skipped ({error})")

    def make_image(array, spacing, direction, origin):
        image = sitk.GetImageFromArray(array.astype(np.float32))
        image.SetSpacing(spacing)
        image.SetDirection(direction)
        image.SetOrigin(origin)
        return image

    def demons_field(fixed, moving, initial=None):
        """Displacement field on the fixed grid (physical mm). `initial`: optional starting field
        (z, y, x, 3 array in patient mm on the same grid) that Demons refines."""
        moving_on_fixed = sitk.Resample(moving, fixed, sitk.Transform(3, sitk.sitkIdentity),
                                        sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        if not by_segmentation:  # grey values are matched; distances must keep their meaning
            matcher = sitk.HistogramMatchingImageFilter()
            matcher.SetNumberOfHistogramLevels(128)
            matcher.SetNumberOfMatchPoints(7)
            matcher.ThresholdAtMeanIntensityOn()
            moving_on_fixed = matcher.Execute(moving_on_fixed, fixed)
        demons = None
        if diffeomorphic and hasattr(sitk, "DiffeomorphicDemonsRegistrationFilter"):
            demons = sitk.DiffeomorphicDemonsRegistrationFilter()
        else:
            if diffeomorphic and not notes.get("no_diffeo"):
                notes["no_diffeo"] = True
                ctl.log("  (this SimpleITK has no diffeomorphic Demons filter: using the classic one)")
            demons = sitk.DemonsRegistrationFilter()
        demons.SetNumberOfIterations(int(iterations))
        sigma = float(smoothing)
        try:        # the smoothing is in voxels: the slices are about 5 times thicker than the pixels, so
            demons.SetStandardDeviations([sigma, sigma, min(sigma, 1.0)])   # the through-plane value stays at 1 voxel at most
        except Exception:  # noqa: BLE001
            demons.SetStandardDeviations(sigma)
        if initial is not None:
            start = sitk.GetImageFromArray(np.asarray(initial, dtype=np.float64), isVector=True)
            start.CopyInformation(fixed)
            return sitk.GetArrayFromImage(demons.Execute(fixed, moving_on_fixed, start)).astype(np.float32)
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
        spacing, direction, origin = geometry_from_coordinate_grids(
            geometry["x"], geometry["y"], geometry["z"])
        if by_outline:
            outer, inner = segmentation_masks(grid_dir, refs[structure], structure)
            reference_of[structure] = {
                "key": ("outline", structure, refs[structure]), "array": inner, "spacing": spacing,
                "direction": direction, "origin": origin, "fixed": None, "masks": (outer, inner)}
            continue
        if by_segmentation:
            key = ("segmentation", structure, refs[structure], tuple(geometry["source_files"]))
            outer, inner = segmentation_masks(grid_dir, refs[structure], structure)
            array = distance_map_volume(outer, inner, spacing)
            ed_masks = (outer, inner)
        else:
            key = tuple(geometry["source_files"])
            if key not in intensity_cache:
                intensity_cache[key] = intensity(geometry["source_files"])
            array = intensity_cache[key]
        reference_of[structure] = {
            "key": key, "array": array, "spacing": spacing, "direction": direction,
            "origin": origin, "fixed": make_image(array, spacing, direction, origin),
            "masks": ed_masks if by_segmentation else None}

    def starts_from_outline(structure):
        """Demons starts from a rough field: the polar mapping for the LV, a volume-matched
        ellipsoid movement for the RV (which has no round cavity around one centre)."""
        return bool(start_from_outline and register_on == REGISTER_SEGMENTATION)

    def meta_of(structure):
        return dict(reference_phase=np.int32(refs[structure]),
                    distance_version=np.int32(DISTANCE_VERSION if register_on == REGISTER_SEGMENTATION else 0),
                    start_from_outline=np.bool_(starts_from_outline(structure)),
                    diffeomorphic=np.bool_(bool(diffeomorphic) and register_on != REGISTER_OUTLINE),
                    wall_volume_kept=np.bool_(bool(keep_wall_volume) and register_on != REGISTER_OUTLINE),
                    max_overlap_loss=np.float64(-1.0 if max_overlap_loss is None else float(max_overlap_loss)),
                    demons_iterations=np.int32(0 if by_outline else iterations),
                    demons_smoothing=np.float64(0.0 if by_outline else smoothing),
                    has_inverse=np.bool_(compute_inverse),
                    register_on=np.asarray(register_on))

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

    def stale_reason(path, reference, sig, ref, structure=STRUCTURE_LV):
        """None when the file is up to date, otherwise why it has to be computed again."""
        if not path.is_file():
            return "no file yet"
        try:
            with np.load(path, allow_pickle=False) as d:
                if "source_signature" not in d:
                    return "file made by an older version (no fingerprint)"
                if "stats_json" not in d:
                    return "no statistics stored yet (for the charts)"
                if not str(d["source_signature"]).startswith("v2:"):
                    return "file made by the previous version (different fingerprint format)"
                if str(d["source_signature"]) != sig:
                    return "the segmentation changed since it was computed"
                if not (np.allclose(d["spacing"], ref["spacing"])
                        and np.allclose(d["origin"], ref["origin"])):
                    return "image grid differs from the stored one"
                if int(d["reference_phase"]) != reference:
                    return f"stored reference phase is {int(d['reference_phase']):02d}, now {reference:02d}"
                if not by_outline and int(d["demons_iterations"]) != int(iterations):
                    return "different number of iterations"
                if not by_outline and abs(float(d["demons_smoothing"]) - float(smoothing)) >= 1e-9:
                    return "different smoothing"
                stored_source = str(d["register_on"]) if "register_on" in d else REGISTER_IMAGE
                if stored_source != register_on:
                    return (f"it was computed with {SOURCE_NAMES.get(stored_source, stored_source)}, "
                            f"now {SOURCE_NAMES[register_on]}")
                if not by_outline:
                    stored_volume = bool(d["wall_volume_kept"]) if "wall_volume_kept" in d else False
                    if stored_volume != bool(keep_wall_volume):
                        return "the wall volume setting changed"
                    wanted_limit = -1.0 if max_overlap_loss is None else float(max_overlap_loss)
                    if keep_wall_volume and (("max_overlap_loss" not in d)
                                             or abs(float(d["max_overlap_loss"]) - wanted_limit) > 1e-9):
                        return "the overlap limit of the wall volume correction changed"
                    stored_diffeo = bool(d["diffeomorphic"]) if "diffeomorphic" in d else False
                    if stored_diffeo != bool(diffeomorphic):
                        return "the Demons type (diffeomorphic or classic) changed"
                    stored_start = bool(d["start_from_outline"]) if "start_from_outline" in d else False
                    if stored_start != starts_from_outline(structure):
                        return "the starting field (contour polar mapping) changed"
                if compute_inverse and "inverse_displacement" not in d:
                    return "inverse fields are missing"
        except Exception as error:  # noqa: BLE001
            return f"file could not be read ({error})"
        return None

    flagged, ed_mask_cache = [], {}
    notes, scales_used = {}, []

    def check_fit(field, structure, phase, phase_masks, ref, before_field=None, extras=None):
        """Log how well the field maps the ED segmentation onto this phase's segmentation; remember
        phases that fit badly. Returns the statistics of this phase (a dict, stored in the file for the
        charts) or None. Never stops the run."""
        try:
            if structure not in ed_mask_cache:
                ed_mask_cache[structure] = segmentation_masks(grid_dir, refs[structure], structure)
            ed = ed_mask_cache[structure]
            if np.shape(ed[0]) != np.shape(phase_masks[0]) or np.shape(ed[0]) != field.shape[:3]:
                return None
            q = registration_quality(field, ed, phase_masks, ref["spacing"], ref["direction"])
            before = None
            if before_field is not None:
                before = registration_quality(before_field, ed, phase_masks, ref["spacing"], ref["direction"])
            ctl.log(quality_text(q, before))
            if q["max_shift_mm"] > 20.0:
                ctl.log(f"  note: the heart moves by {q['max_shift_mm']:.0f} mm in slice {q.get('shift_slice', 0)}; "
                        f"look at that slice in the 2D Viewer (phase {refs[structure]:02d} against {phase:02d}): "
                        "a changing segmentation at the end of the stack looks like movement")
            if not (q["dice_cavity"] >= 0.90 and q["dice_outer"] >= 0.90 and q["folded_pct"] <= 1.0):
                flagged.append(f"{structure.upper()} phase {phase:02d}: cavity {q['dice_cavity']:.2f}, "
                               f"outer {q['dice_outer']:.2f}, folded {q['folded_pct']:.1f} %")
            voxel = float(np.prod(np.asarray(ref["spacing"], dtype=np.float64)))
            inner_ph = np.asarray(phase_masks[1], bool)
            wall_ph = (np.asarray(phase_masks[0], bool) | inner_ph) & ~inner_ph
            stats = dict(
                phase=int(phase), structure=structure, reference_phase=int(refs[structure]),
                cavity_overlap=float(q["dice_cavity"]), outer_overlap=float(q["dice_outer"]),
                folded_pct=float(q["folded_pct"]), max_shift_mm=float(q["max_shift_mm"]),
                wall_volume_change_pct=float(q.get("wall_volume_change_pct", 0.0)),
                wall_det_hist=list(q.get("wall_det_hist", [])),
                wall_mask_mm3=float(np.count_nonzero(wall_ph)) * voxel,
                cavity_mask_mm3=float(np.count_nonzero(inner_ph)) * voxel)
            if before is not None:
                stats.update(start_cavity_overlap=float(before["dice_cavity"]),
                             start_outer_overlap=float(before["dice_outer"]))
            stats.update(extras or {})
            return stats
        except Exception as error:  # noqa: BLE001
            ctl.log(f"  check skipped ({error})")
            return None

    def stats_meta(stats):
        """The statistics of one phase as an array that goes into the .npz file."""
        return {"stats_json": np.asarray(json.dumps(stats))} if stats else {}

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
                reason = stale_reason(out_path, reference, sig, ref, structure)
                if reason is None:
                    ctl.log(f"{tag} phase {phase:02d}: up to date, skipped")
                    continue
                ctl.log(f"{tag} phase {phase:02d}: computing again ({reason})")

            moving_geometry = load_geometry(grid_dir, phase, seg_file)
            cache_key = (ref["key"], tuple(moving_geometry["source_files"]),
                         structure if by_segmentation else None)   # (the starting field depends on the structure too)
            if cache_key in computed:
                arrays, message = computed[cache_key]
                reuse_stats = check_fit(arrays["displacement"], structure, phase,
                                        segmentation_masks(grid_dir, phase, structure), ref)
                np.savez_compressed(out_path, **arrays, **meta, **stats_meta(reuse_stats))
                ctl.log(f"{tag} phase {phase:02d}: same registration as the other structure, "
                        f"registration reused; saved {out_path.name}")
                continue

            if by_outline:
                ctl.log(f"Following the cavity outline from reference phase {reference:02d} -> "
                        f"phase {phase:02d} ({tag}), slice by slice (no registration)")
            else:
                ctl.log(f"Registering reference phase {reference:02d} -> phase {phase:02d} ({tag})"
                        + (" on the segmentation distance maps" if by_segmentation else ""))
            m_spacing, m_direction, m_origin = geometry_from_coordinate_grids(
                moving_geometry["x"], moving_geometry["y"], moving_geometry["z"])
            if by_outline:
                if not (np.allclose(m_spacing, ref["spacing"], atol=1e-3)
                        and np.allclose(m_direction, ref["direction"], atol=1e-3)
                        and np.allclose(m_origin, ref["origin"], atol=1e-2)
                        and np.shape(moving_geometry["x"]) == ref["array"].shape):
                    raise ValueError(
                        f"Phase {phase:02d} lies on a different image grid than the reference phase "
                        f"{reference:02d}; 'Contour polar mapping' needs the same grid in every phase.")
                outer, inner = segmentation_masks(grid_dir, phase, structure)
                ed_outer, ed_inner = ref["masks"]
                sx, sy, sz = (float(v) for v in ref["spacing"])
                motion = outline_motion(ed_inner, ed_outer, inner, outer, sx, sy, sz)
                shape = ref["array"].shape
                field = outline_displacement(motion, shape, sx, sy, ref["direction"])
                magnitude = np.linalg.norm(field, axis=-1).astype(np.float32)
                arrays = dict(displacement=field, magnitude=magnitude,
                              spacing=np.asarray(ref["spacing"], dtype=np.float64),
                              direction=np.asarray(ref["direction"], dtype=np.float64),
                              origin=np.asarray(ref["origin"], dtype=np.float64))
                n_used, n_all = int(motion["used"].sum()), len(motion["used"])
                message = (f"  slices with a cavity outline in both phases: {n_used} of {n_all}"
                           + ("" if n_used == int(np.count_nonzero(ed_inner.any(axis=(1, 2))))
                              else " (the others of the heart are filled in from their neighbours)")
                           + f"; forward max={float(np.nanmax(magnitude)):.2f} mm")
                if compute_inverse:
                    inverse_field = outline_displacement(motion, shape, sx, sy, ref["direction"],
                                                         inverse=True)
                    inverse_magnitude = np.linalg.norm(inverse_field, axis=-1).astype(np.float32)
                    arrays.update(inverse_displacement=inverse_field,
                                  inverse_magnitude=inverse_magnitude,
                                  inverse_spacing=np.asarray(ref["spacing"], dtype=np.float64),
                                  inverse_direction=np.asarray(ref["direction"], dtype=np.float64),
                                  inverse_origin=np.asarray(ref["origin"], dtype=np.float64))
                stats = check_fit(field, structure, phase, (outer, inner), ref)
                np.savez_compressed(out_path, **arrays, **meta, **stats_meta(stats))
                ctl.log(f"  saved {out_path.name};{message}")
                continue
            if by_segmentation:
                outer, inner = segmentation_masks(grid_dir, phase, structure)
                moving_array = distance_map_volume(outer, inner, m_spacing)
            else:
                moving_key = tuple(moving_geometry["source_files"])
                if moving_key not in intensity_cache:
                    intensity_cache[moving_key] = intensity(moving_geometry["source_files"])
                moving_array = intensity_cache[moving_key]
            moving = make_image(moving_array, m_spacing, m_direction, m_origin)

            initial_forward = initial_inverse = None
            if starts_from_outline(structure):
                same_grid = (np.allclose(m_spacing, ref["spacing"], atol=1e-3)
                             and np.allclose(m_direction, ref["direction"], atol=1e-3)
                             and np.allclose(m_origin, ref["origin"], atol=1e-2)
                             and moving_array.shape == ref["array"].shape)
                if same_grid and structure == STRUCTURE_LV:
                    ed_outer, ed_inner = ref["masks"]
                    sx, sy, sz = (float(v) for v in ref["spacing"])
                    motion = outline_motion(ed_inner, ed_outer, inner, outer, sx, sy, sz)
                    initial_forward = outline_displacement(motion, ref["array"].shape, sx, sy, ref["direction"])
                    if compute_inverse:
                        initial_inverse = outline_displacement(motion, ref["array"].shape, sx, sy,
                                                               ref["direction"], inverse=True)
                    ctl.log("  Demons starts from the contour polar mapping and refines it")
                elif same_grid:
                    ed_outer, ed_inner = ref["masks"]
                    ed_cavity = ed_inner if ed_inner.any() else ed_outer
                    ph_cavity = inner if inner.any() else outer
                    initial_forward = moment_displacement(ed_cavity, ph_cavity, ref["spacing"],
                                                          ref["direction"], ref["origin"])
                    if compute_inverse:
                        initial_inverse = moment_displacement(ed_cavity, ph_cavity, ref["spacing"],
                                                              ref["direction"], ref["origin"], inverse=True)
                    ctl.log("  Demons starts from a volume-matched movement of the whole structure "
                            "(centre and size) and refines it")
                else:
                    ctl.log("  this phase lies on a different grid: Demons starts from zero movement")

            field = demons_field(ref["fixed"], moving, initial_forward)
            phase_masks = segmentation_masks(grid_dir, phase, structure)
            ed_masks = ed_mask_cache.get(structure) or ed_mask_cache.setdefault(
                structure, segmentation_masks(grid_dir, refs[structure], structure))
            safe = np.shape(ed_masks[0]) == np.shape(phase_masks[0]) == field.shape[:3]
            raw_field = field
            scale_forward = None
            if safe:
                try:
                    field, scale_forward = safe_blend(initial_forward, field, ed_masks, phase_masks,
                                                      ref["spacing"], ref["direction"])
                    scales_used.append(scale_forward)
                    if scale_forward < 1.0:
                        ctl.log(f"  Demons correction used at {100 * scale_forward:.0f} % "
                                "(the full Demons field folds or fits the segmentations worse)")
                except Exception as error:  # noqa: BLE001
                    ctl.log(f"  Demons correction not checked ({error})")
                    field = raw_field
            extras = {"demons_scale": float(scale_forward) if scale_forward is not None else None}
            if keep_wall_volume and safe:
                try:
                    field, info = enforce_wall_volume(field, ed_masks, phase_masks, ref["spacing"], ref["direction"],
                                                      max_overlap_loss)
                    qb, qa = info["q_before"], info["q_after"]
                    why = {"overlap": "the overlap limit", "folding": "folding", None: ""}[info["limited_by"]]
                    ctl.log(f"  wall volume correction used at {100 * info['t']:.0f} %"
                            + (f" (full correction refused by {why})" if info["limited_by"] else "")
                            + f": wall volume change {info['before_pct']:+.0f} % -> {info['after_pct']:+.0f} %; "
                              f"cavity overlap {qb['dice_cavity']:.3f} -> {qa['dice_cavity']:.3f}, "
                              f"wall+cavity overlap {qb['dice_outer']:.3f} -> {qa['dice_outer']:.3f}")
                    extras.update(volume_scale=float(info["t"]), volume_limited_by=info["limited_by"],
                                  volume_change_before_pct=float(info["before_pct"]),
                                  cavity_overlap_before_volume=float(qb["dice_cavity"]),
                                  outer_overlap_before_volume=float(qb["dice_outer"]),
                                  wall_det_hist_before=list(qb["wall_det_hist"]))
                except Exception as error:  # noqa: BLE001
                    ctl.log(f"  wall volume correction skipped ({error})")
            stats = check_fit(field, structure, phase, phase_masks, ref, initial_forward, extras)
            magnitude = np.linalg.norm(field, axis=-1).astype(np.float32)
            arrays = dict(displacement=field, magnitude=magnitude,
                          spacing=np.asarray(ref["spacing"], dtype=np.float64),
                          direction=np.asarray(ref["direction"], dtype=np.float64),
                          origin=np.asarray(ref["origin"], dtype=np.float64))
            message = f"  forward max={float(np.nanmax(magnitude)):.2f} mm"

            if compute_inverse:
                # x_phase -> x_ED on the phase grid (the viewer negates it to show ED->phase)
                ctl.check()
                inverse_field = demons_field(moving, ref["fixed"], initial_inverse)
                if safe:
                    try:
                        inverse_field, scale_inverse = safe_blend(
                            initial_inverse, inverse_field, phase_masks, ed_masks, m_spacing, m_direction)
                        if scale_inverse < 1.0:
                            ctl.log(f"  inverse Demons correction used at {100 * scale_inverse:.0f} %")
                    except Exception as error:  # noqa: BLE001
                        ctl.log(f"  inverse correction not checked ({error})")
                if keep_wall_volume and safe:
                    try:
                        inverse_field = enforce_wall_volume(inverse_field, phase_masks, ed_masks,
                                                            m_spacing, m_direction, max_overlap_loss)[0]
                    except Exception as error:  # noqa: BLE001
                        ctl.log(f"  inverse wall volume correction skipped ({error})")
                inverse_magnitude = np.linalg.norm(inverse_field, axis=-1).astype(np.float32)
                arrays.update(inverse_displacement=inverse_field,
                              inverse_magnitude=inverse_magnitude,
                              inverse_spacing=np.asarray(m_spacing, dtype=np.float64),
                              inverse_direction=np.asarray(m_direction, dtype=np.float64),
                              inverse_origin=np.asarray(m_origin, dtype=np.float64))
                message += f", inverse max={float(np.nanmax(inverse_magnitude)):.2f} mm"

            np.savez_compressed(out_path, **arrays, **meta, **stats_meta(stats))
            computed[cache_key] = (arrays, message)
            ctl.log(f"  saved {out_path.name};{message}")
        # (memory: only this phase's registrations are kept)

    ctl.progress(len(all_phases), len(all_phases))
    if scales_used:
        share = np.asarray(scales_used) * 100.0
        ctl.log(f"\nShare of the Demons correction that could be used: median {np.median(share):.0f} %, "
                f"at least 50 % in {int(np.sum(share >= 50))} of {len(share)} phases.")
        if np.median(share) < 30.0:
            ctl.log("  The starting field already fits the segmentations; Demons adds little on top of it.")
    if flagged:
        ctl.log("\nPhases whose field fits the segmentation badly (overlap < 0.90 or folded > 1 %):")
        for line in flagged:
            ctl.log("  " + line)
    ctl.log("\nRegistration finished. Inspect the fields before interpreting them physiologically.")
    ctl.log("Statistics charts (overlap, folding, wall volume, shifts, histograms): use 'Show statistics charts' "
            "on this tab.")
    return {"reference": refs[structures[0]], "references": dict(refs)}


# ============================================================
# STATISTICS (charts of the numbers in the log)
# ============================================================

STAT_COLOURS = {STRUCTURE_LV: "#1d4ea8", STRUCTURE_RV: "#c25e00"}        # dark: the main series
STAT_LIGHT = {STRUCTURE_LV: "#7db3f5", STRUCTURE_RV: "#f7b878"}          # light: the comparison series


def shade(structure, light):
    """Dark blue (LV) / dark orange (RV) for the main series, the light version for the comparison series."""
    return (STAT_LIGHT if light else STAT_COLOURS).get(structure, "#999999" if light else "#444444")


def load_statistics(grid_dir, structure):
    """The per-phase statistics stored in the displacement files of one structure, sorted by phase:
    a list of dicts (empty when there are none)."""
    found = []
    for folder in sorted(Path(grid_dir).glob("Phase_*")):
        path = folder / STRUCTURE_FILES[structure][1]
        if not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                if "stats_json" in data.files:
                    found.append(json.loads(str(data["stats_json"])))
        except Exception:  # noqa: BLE001 - a damaged file is simply left out
            continue
    return sorted(found, key=lambda row: row["phase"])


SCALAR_STATS = ("phase", "structure", "reference_phase", "cavity_overlap", "outer_overlap", "folded_pct",
                "max_shift_mm", "wall_volume_change_pct", "wall_mask_mm3", "cavity_mask_mm3",
                "start_cavity_overlap", "start_outer_overlap", "demons_scale", "volume_scale",
                "volume_limited_by", "volume_change_before_pct", "cavity_overlap_before_volume",
                "outer_overlap_before_volume")


def has_statistics(grid_dir, structure):
    """True when at least one displacement file of this structure holds statistics."""
    try:
        folders = sorted(Path(grid_dir).glob("Phase_*"))
    except OSError:
        return False
    for folder in folders:
        path = folder / STRUCTURE_FILES[structure][1]
        if not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                if "stats_json" in data.files:
                    return True
        except Exception:  # noqa: BLE001
            continue
    return False


def write_statistics_csv(stats_by_structure, path):
    """One row per structure and phase with the numbers behind the charts."""
    import csv
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(SCALAR_STATS)
        for rows in stats_by_structure.values():
            for row in rows:
                writer.writerow([row.get(key, "") if row.get(key) is not None else "" for key in SCALAR_STATS])


# the short description shown when the mouse rests over a chart: (row, column) -> text
PANEL_HELP = {
    (0, 0): "Overlap with the segmentation, per phase.\nDice score between the ED outline moved by the field and your "
            "real mask of that phase (1 = identical). Low values mean the field does not follow your contours there.",
    (0, 1): "The same overlap values as a histogram: how many phases fall in each overlap range.\n"
            "A narrow bar group near 1 is good; a tail to the left shows a few badly matched phases.",
    (0, 2): "Wall volume change of the field, per phase (median over the wall).\n"
            "Muscle is nearly incompressible, so this should stay close to 0 %. Light: before the wall volume "
            "correction, dark: final.",
    (0, 3): "The wall volume change values as a histogram over the phases.\n"
            "Dark: final, light: before the correction. After the correction the bars should sit around 0 %.",
    (1, 0): "Largest single shift of any point inside the heart, per phase, in mm.\n"
            "Smooth curves are expected. Sharp spikes can point to a badly matched region in that phase.",
    (1, 1): "The largest-shift values as a histogram: how many phases have a largest shift of a given size.\n"
            "Isolated bars far to the right are the spikes seen in the line chart.",
    (1, 2): "Volume change of single wall points, all phases pooled.\n"
            "Determinant 1 = no change, 0.5 = squeezed to half, 2 = doubled. A narrow peak at 1 means the "
            "field is locally volume-preserving. Dark: final, light: before the correction.",
    (1, 3): "The same wall point volume changes, but only for end-systole (the phase with the smallest cavity).\n"
            "This is the moment that matters most for radial strain; the spread is usually widest here.",
    (2, 0): "Folding of the field, per phase: share of the heart volume where the field folds onto itself.\n"
            "Folded regions are physically impossible, so this should stay at 0 %.",
    (2, 1): "How much of each correction could be used, per phase.\n"
            "Dark: share of the Demons correction kept by the safety blend (low = result mostly the rough start "
            "field). Light: share of the wall volume correction allowed by the folding and overlap limits.",
    (2, 2): "Cost of the wall volume correction in overlap, per phase.\n"
            "Dice before the correction minus Dice after it. Values near the allowed limit mean the limit "
            "may be holding the correction back.",
    (2, 3): "Volume of your segmentation masks by phase, in % of the reference phase.\n"
            "Dark: wall, light: cavity. If the wall changes a lot here, a constant wall volume in the field "
            "cannot match your masks everywhere.",
}


def statistics_figure(stats_by_structure, title="Displacement statistics"):
    """Line charts per phase and histograms of the statistics of the displacement run, as a matplotlib
    Figure (12 panels). stats_by_structure: {'lv': [row, ...], 'rv': [...]} from load_statistics.
    Phases are shown from 1, like in the viewers. Raises ImportError when matplotlib is missing."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    fig = Figure(figsize=(20.0, 12.5))
    fig.suptitle(title, fontsize=14)
    axes = fig.subplots(3, 4)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.92, bottom=0.05, hspace=0.50, wspace=0.30)
    names = {STRUCTURE_LV: "LV", STRUCTURE_RV: "RV"}
    many = len(stats_by_structure) > 1

    def column(rows, key):
        return np.array([np.nan if r.get(key) is None else float(r[key]) for r in rows], dtype=float)

    def lines(ax, heading, series, ylabel, zero=None, mark=None, data=None):
        """series: list of (key, line style, label); one line per structure and series."""
        drawn = 0
        for structure, rows in (data if data is not None else stats_by_structure).items():
            x = column(rows, "phase") + 1
            for key, style, label in sorted(series, key=lambda item: item[1] != "light"):   # dark drawn last, on top
                y = column(rows, key)
                if np.isfinite(y).any():
                    drawn += 1
                    ax.plot(x, y, "-", color=shade(structure, style == "light"), lw=1.8,
                            label=f"{names.get(structure, structure)} {label}" if many else label)
        if not drawn:
            ax.text(0.5, 0.5, "not available for this run\n(the setting was off)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10, color="#777777")
        if zero is not None:
            ax.axhline(zero, color="#bbbbbb", lw=0.8)
        if mark is not None:
            ax.axhline(mark, color="#bbbbbb", lw=0.8)
        ax.set_title(heading, fontsize=10)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Phase (first phase = 1)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, frameon=False)

    # row 1
    lines(axes[0, 0], "Overlap with the segmentation\ndark: cavity, light: wall + cavity",
          [("cavity_overlap", "dark", "cavity"), ("outer_overlap", "light", "wall + cavity")], "Dice overlap (1 = perfect)", mark=0.90)
    lines(axes[0, 2], "Wall volume change of the field\nlight: before the correction, dark: final",
          [("volume_change_before_pct", "light", "before"), ("wall_volume_change_pct", "dark", "final")],
          "Median volume change of the wall (%)", zero=0.0)
    lines(axes[2, 0], "Folding of the field", [("folded_pct", "dark", "folded")], "Heart volume that is folded (%)", zero=0.0)
    # row 2
    lines(axes[1, 0], "Largest displacement inside the heart", [("max_shift_mm", "dark", "largest shift")], "mm")
    scale_rows = {}
    for structure, rows in stats_by_structure.items():
        scale_rows[structure] = [dict(r, demons_pct=None if r.get("demons_scale") is None else 100 * r["demons_scale"],
                                      volume_pct=None if r.get("volume_scale") is None else 100 * r["volume_scale"])
                                 for r in rows]
    saved = dict(stats_by_structure)
    lines(axes[2, 1], "Share of each correction that could be used\ndark: Demons, light: wall volume",
          [("demons_pct", "dark", "Demons"), ("volume_pct", "light", "wall volume")], "Share used (%)", data=scale_rows)
    cost_rows = {}
    for structure, rows in saved.items():
        cost_rows[structure] = [dict(r, cost_cavity=None if r.get("cavity_overlap_before_volume") is None
                                     else r["cavity_overlap_before_volume"] - r["cavity_overlap"],
                                     cost_outer=None if r.get("outer_overlap_before_volume") is None
                                     else r["outer_overlap_before_volume"] - r["outer_overlap"]) for r in rows]
    lines(axes[2, 2], "Overlap lost to the wall volume correction\ndark: cavity, light: wall + cavity",
          [("cost_cavity", "dark", "cavity"), ("cost_outer", "light", "wall + cavity")], "Dice before - after", zero=0.0,
          data=cost_rows)
    # row 3: volumes of the segmentation and histograms over the phases
    rel_rows = {}
    for structure, rows in saved.items():
        ref = next((r for r in rows if r["phase"] == r["reference_phase"]), None)
        wall0 = max((r["wall_mask_mm3"] for r in rows), default=1.0) if ref is None else ref["wall_mask_mm3"]
        cav0 = max((r["cavity_mask_mm3"] for r in rows), default=1.0) if ref is None else ref["cavity_mask_mm3"]
        rel_rows[structure] = [dict(r, wall_rel=100.0 * r["wall_mask_mm3"] / max(wall0, 1e-9),
                                    cavity_rel=100.0 * r["cavity_mask_mm3"] / max(cav0, 1e-9)) for r in rows]
    lines(axes[2, 3], "Volume of the segmentation\ndark: wall, light: cavity (reference phase = 100 %)",
          [("wall_rel", "dark", "wall"), ("cavity_rel", "light", "cavity")], "% of the value at the reference phase",
          mark=100.0, data=rel_rows)

    def phase_hist(ax, heading, key_label, xlabel, bins):
        ax.set_title(heading, fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Number of phases", fontsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.25)
        for structure, rows in saved.items():
            groups = []                    # (values, colour, label)
            for key, label, hatch in key_label:
                values = column(rows, key)
                values = values[np.isfinite(values)]
                if values.size:
                    groups.append((values, shade(structure, hatch is not None),
                                   (f"{names.get(structure, structure)} " if many else "") + label))
            for (values, colour, text), (_, _, hatch) in zip(groups, [k for k in key_label if np.isfinite(column(rows, k[0])).any()]):
                if hatch is None:       # the main series: filled bars
                    ax.hist(values, bins=bins, histtype="bar", color=colour, label=text)
                else:                   # the comparison series: a solid outline in front, so no colours mix
                    counts, edges = np.histogram(values, bins=bins)          # a plain thick line along the bar tops
                    n_bins, first = len(counts), True
                    i = 0
                    while i < n_bins:
                        if counts[i] == 0:
                            i += 1
                            continue
                        j = i
                        while j + 1 < n_bins and counts[j + 1] > 0:
                            j += 1
                        xs, ys = [edges[i]], [0.0]
                        for k in range(i, j + 1):
                            xs += [edges[k], edges[k + 1]]
                            ys += [counts[k], counts[k]]
                        xs.append(edges[j + 1])
                        ys.append(0.0)
                        ax.plot(xs, ys, "-", color=colour, linewidth=1.8, solid_joinstyle="miter", zorder=3,
                                label=text if first else None)
                        first = False
                        i = j + 1
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, frameon=False)

    phase_hist(axes[0, 1], "Spread of the overlap over the phases\ndark: cavity, light: wall + cavity",
               [("cavity_overlap", "cavity", None), ("outer_overlap", "wall + cavity", "dash")],
               "Dice overlap", np.linspace(0.5, 1.0, 26))
    phase_hist(axes[0, 3], "Spread of the wall volume change over the phases\ndark: final, light: before the correction",
               [("wall_volume_change_pct", "final", None), ("volume_change_before_pct", "before", "dash")],
               "Median volume change of the wall (%)", np.linspace(-60, 30, 31))
    # row 4: voxel level
    edges = JACOBIAN_EDGES
    centres = 0.5 * (edges[:-1] + edges[1:])

    def jacobian_panel(ax, heading, pick):
        ax.set_title(heading, fontsize=10)
        ax.set_xlabel("Volume factor of a wall point (1 = no change, 0.5 = half)", fontsize=9)
        ax.set_ylabel("Share of the wall points (%)", fontsize=9)
        ax.grid(alpha=0.25)
        for structure, rows in saved.items():
            after, before = pick(rows)
            if after is not None and after.sum() > 0:                 # filled bars behind, outline in front
                ax.bar(centres, 100.0 * after / after.sum(), width=edges[1] - edges[0], color=shade(structure, False),
                       label=(f"{names.get(structure, structure)} " if many else "") + "final")
            if before is not None and before.sum() > 0:
                ax.step(centres, 100.0 * before / before.sum(), where="mid", color=shade(structure, True), lw=2.0,
                        label=(f"{names.get(structure, structure)} " if many else "") + "before the correction")
        ax.axvline(1.0, color="#bbbbbb", lw=0.8)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, frameon=False)

    def pooled(rows):
        after = np.sum([r["wall_det_hist"] for r in rows if r.get("wall_det_hist")], axis=0) if rows else None
        have = [r["wall_det_hist_before"] for r in rows if r.get("wall_det_hist_before")]
        return after, (np.sum(have, axis=0) if have else None)

    def end_systole(rows):
        row = min(rows, key=lambda r: r["cavity_mask_mm3"]) if rows else None
        if row is None:
            return None, None
        return (np.asarray(row["wall_det_hist"]) if row.get("wall_det_hist") else None,
                np.asarray(row["wall_det_hist_before"]) if row.get("wall_det_hist_before") else None)

    jacobian_panel(axes[1, 2], "Volume change of the wall, all phases together", pooled)
    jacobian_panel(axes[1, 3], "Volume change of the wall at end-systole\n(the phase with the smallest cavity)", end_systole)
    phase_hist(axes[1, 1], "Spread of the largest displacement over the phases",
               [("max_shift_mm", "largest shift (mm)", None)], "mm", np.linspace(0, 40, 21))
    fig.panel_help = [(axes[r, c], text) for (r, c), text in PANEL_HELP.items()]
    return fig


def figure_png(fig, dpi=80):
    """The PNG bytes of a matplotlib figure."""
    import io
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    return buffer.getvalue()


def panel_regions(fig):
    """(left, bottom, right, top, text) of each chart with its title and labels, as fractions of the picture
    (the origin at the bottom left), for showing a description when the mouse rests on a chart."""
    regions = []
    for ax, text in getattr(fig, "panel_help", []):
        box = ax.get_position()
        regions.append((box.x0 - 0.035, box.y0 - 0.045, box.x1 + 0.005, box.y1 + 0.05, text))
    return regions


class HoverPicture(QLabel):
    """A picture that shows a description when the mouse rests on one of its chart regions."""

    def __init__(self, regions=()):
        super().__init__()
        self.regions = list(regions)
        self.setMouseTracking(True)

    def text_at(self, x, y):
        width, height = max(self.width(), 1), max(self.height(), 1)
        fx, fy = x / width, 1.0 - y / height
        for left, bottom, right, top, text in self.regions:
            if left <= fx <= right and bottom <= fy <= top:
                return text
        return ""

    def mouseMoveEvent(self, event):
        text = self.text_at(event.pos().x(), event.pos().y())
        if text:
            QToolTip.showText(event.globalPos(), text, self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)


class StatisticsDialog(QDialog):
    """The statistics charts of one patient in a scrollable window, with buttons to save them."""

    def __init__(self, parent, title, png, stats_by_structure, message="", regions=()):
        super().__init__(parent)
        self.png, self.stats = png, stats_by_structure
        self.setWindowTitle(title)
        self.resize(1300, 820)
        layout = QVBoxLayout(self)
        self.scroll = QScrollArea()
        self.picture = HoverPicture(regions)
        if png:
            pixmap = QPixmap()
            pixmap.loadFromData(png)
            self.picture.setPixmap(pixmap)
        else:
            self.picture.setText(message)
            self.picture.setWordWrap(True)
        self.scroll.setWidget(self.picture)
        layout.addWidget(self.scroll)
        row = QHBoxLayout()
        self.save_png = QPushButton("Save charts (PNG)")
        self.save_png.setEnabled(bool(png))
        self.save_png.clicked.connect(self._save_png)
        self.save_csv = QPushButton("Save values (CSV)")
        self.save_csv.clicked.connect(self._save_csv)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        for button in (self.save_png, self.save_csv):
            row.addWidget(button)
        row.addStretch()
        row.addWidget(close)
        layout.addLayout(row)

    def _save_png(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save charts", "displacement_statistics.png", "PNG (*.png)")
        if path:
            with open(path, "wb") as handle:
                handle.write(self.png)

    def _save_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save values", "displacement_statistics.csv", "CSV (*.csv)")
        if path:
            write_statistics_csv(self.stats, path)


# ============================================================
# TAB
# ============================================================


def _red(text):
    """Bold dark-red rich text."""
    return f'<span style="color:#8b0000; font-weight:bold;">{escape(text)}</span>'


def sync_start_option(tab):
    """The 'start from a rough field' tick box is for Contour-based Demons only."""
    start = getattr(tab, "start_check", None)
    if start is not None:
        start.setEnabled(tab.source_combo.currentData() == REGISTER_SEGMENTATION)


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
        self.smooth_spin.setValue(2.0)
        smooth_tip = ("How strongly the displacement field is blurred (Gaussian standard deviation, "
                      "in voxels) after each step, so that neighbouring points move together.\n"
                      "Larger: smoother, more physically plausible field, less noise, but small "
                      "local motion is smeared out.\n"
                      "Smaller: more detail, but noisier and less stable.\n"
                      "Typical: 1 - 3 (default 2.0). In the through-plane direction the value is capped at 1 voxel, "
                      "because the slices are thick.")
        self.smooth_spin.setToolTip(smooth_tip)
        self.form.addRow("Field smoothing (std dev, voxels)", self.smooth_spin)
        self.form.labelForField(self.smooth_spin).setToolTip(smooth_tip)
        self.source_combo = QComboBox()   # the best option for the cavity first = the default
        self.source_combo.addItem("Contour polar mapping (no registration, LV only)", REGISTER_OUTLINE)
        self.source_combo.addItem("Contour-based Demons (signed distance maps)", REGISTER_SEGMENTATION)
        self.source_combo.addItem("Intensity-based Demons (image grey values)", REGISTER_IMAGE)
        source_tip = ("How the movement is found.\n"
                      "Contour polar mapping (default): no registration. In every short-axis slice each "
                      "point keeps its direction (polar angle) from the centre of the cavity and is moved "
                      "radially so that the cavity contour (and the outer contour, if there is a wall) "
                      "lands exactly on the contour of the other phase. Smooth, exact for the cavity and "
                      "equal to the dashed outline curve. Slices without a cavity in one of the phases "
                      "are filled in from their neighbours. There is no movement along the long axis "
                      "(so no longitudinal strain or twist), and inside the muscle there is only the even "
                      "stretch between the two contours. Left ventricle only.\n"
                      "Contour-based Demons: Demons registration on signed distance maps made from your "
                      "segmentation (distance to the cavity and to the outer contour). The maps change "
                      "smoothly everywhere, so the motion follows your contours, and no DICOM files are "
                      "needed. It can find long-axis movement and twist, but it can overshoot where the "
                      "deformation is large (deep systole).\n"
                      "Intensity-based Demons: Demons registration on the DICOM grey values. Inside the "
                      "bright blood the picture is flat, so the movement there is only a smooth guess "
                      "from the edges, and sliding along the wall cannot be seen. Large inward movement "
                      "of the wall is often under-estimated.")
        self.source_combo.setToolTip(source_tip)
        self.source_combo.setCurrentIndex(0)
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        self.structure_combo.currentIndexChanged.connect(self._sync_source_options)
        self._source_auto_switched = False
        self.form.addRow("Displacement method", self.source_combo)
        self.form.labelForField(self.source_combo).setToolTip(source_tip)
        self.start_check = QCheckBox("Start Demons from a rough field (LV: polar mapping, RV: matched volume)")
        self.start_check.setChecked(True)
        start_tip = ("Contour-based Demons: instead of searching from zero movement, Demons starts from a rough "
                     "field and only refines it. Left ventricle: the Contour polar mapping field. Right ventricle "
                     "(no round cavity around one centre): each phase's mask is treated as an ellipsoid and the ED "
                     "ellipsoid is moved and stretched onto it, so only the shape detail is left for Demons. Big "
                     "movements (deep systole) are then much less likely to end in a wrong solution. Greyed out "
                     "for the other methods.")
        self.start_check.setToolTip(start_tip)
        self.form.addRow(self.start_check)
        self.diffeo_check = QCheckBox("Diffeomorphic Demons (the field cannot fold; recommended)")
        self.diffeo_check.setChecked(True)
        self.diffeo_check.setToolTip(
            "Demons built from many small, invertible steps. A classic Demons field can fold over itself "
            "(physically impossible, gives wild strain); the diffeomorphic version cannot. Slightly slower. "
            "Used by the two Demons methods.")
        self.form.addRow(self.diffeo_check)
        self.volume_check = QCheckBox("Keep the wall volume constant (incompressible muscle; recommended)")
        self.volume_check.setChecked(True)
        self.volume_check.setToolTip(
            "Heart muscle hardly changes its volume. Without this the Demons field often squeezes the wall "
            "(in your data the wall lost up to about half of its volume in systole), which makes the radial "
            "strain (thickening) far too small. After the registration the field is corrected so that the "
            "volume of the wall stays the same: where the wall shortens around the ring it thickens. The cavity "
            "is not constrained. The log shows the wall volume change before and after. Greyed out for the "
            "contour polar mapping.")
        self.form.addRow(self.volume_check)
        self.overlap_spin = QDoubleSpinBox()
        self.overlap_spin.setRange(0.0, 1.0)
        self.overlap_spin.setSingleStep(0.01)
        self.overlap_spin.setDecimals(2)
        self.overlap_spin.setValue(0.05)
        overlap_tip = ("A soft limit for the wall volume correction: the correction is only used as far as the "
                       "overlap with your segmentation (cavity and wall + cavity, Dice) does not fall by more than "
                       "this. 0.05 = at most 5 points of overlap may be given up. 0.00 = the correction may not "
                       "worsen the overlap at all (it will then do very little where the masks disagree with a "
                       "constant wall volume). 1.00 = no limit: the volume is made constant whatever it costs. "
                       "The log shows, for every phase, the share of the correction used and the overlap before "
                       "and after.")
        self.overlap_spin.setToolTip(overlap_tip)
        self.form.addRow("Largest overlap loss allowed for it (Dice)", self.overlap_spin)
        self.form.labelForField(self.overlap_spin).setToolTip(overlap_tip)
        self.volume_check.toggled.connect(lambda on: self._sync_overlap_limit())
        self.stats_button = QPushButton("Show displacement statistics")
        self.stats_button.setToolTip("Charts of the numbers in the log (overlap, folding, wall volume, shifts): "
                                     "line charts per phase and histograms of their spread, with buttons to save "
                                     "the charts and the values. Greyed out until the displacement has been "
                                     "computed for the selected patient(s) and structure(s).")
        self.stats_button.clicked.connect(self.show_statistics)
        self._stat_dialogs = []
        self._place_stats_button()
        self.structure_combo.currentIndexChanged.connect(self.update_stats_button)
        self.update_stats_button()
        self.inverse_check = QCheckBox("Also compute inverse fields (needed to colour the actual phase mesh; doubles run time)")
        self.inverse_check.setChecked(True)
        self.form.addRow(self.inverse_check)
        self.skip_check = QCheckBox("Skip phases already computed with identical settings")
        self.skip_check.setChecked(True)
        self.form.addRow(self.skip_check)
        self.update_slot_options()
        self._sync_source_options()

    def _sync_source_options(self, *_):
        """Contour polar mapping is for the left ventricle only: grey it out for RV / LV and RV and move
        to Contour-based Demons; go back when the structure is set to LV again."""
        if not hasattr(self, "source_combo"):
            return
        lv_only = self.structure_combo.currentData() == STRUCTURE_LV
        index = self.source_combo.findData(REGISTER_OUTLINE)
        self.source_combo.model().item(index).setEnabled(lv_only)
        if not lv_only and self.source_combo.currentData() == REGISTER_OUTLINE:
            self._source_auto_switched = True
            self.source_combo.setCurrentIndex(self.source_combo.findData(REGISTER_SEGMENTATION))
        elif lv_only and self._source_auto_switched:
            self._source_auto_switched = False
            self.source_combo.setCurrentIndex(index)
        sync_start_option(self)

    def _source_changed(self, *_):
        """Iterations and smoothing belong to Demons: grey them out for the cavity outlines."""
        if self.source_combo.currentData() != REGISTER_OUTLINE and self.structure_combo.currentData() == STRUCTURE_LV:
            self._source_auto_switched = False       # the user chose this one: do not switch back
        demons = self.source_combo.currentData() != REGISTER_OUTLINE
        sync_start_option(self)
        diffeo = getattr(self, "diffeo_check", None)
        if diffeo is not None:
            diffeo.setEnabled(demons)
        volume = getattr(self, "volume_check", None)
        if volume is not None:
            volume.setEnabled(demons)
        self._sync_overlap_limit()
        for widget in (self.iter_spin, self.smooth_spin):
            widget.setEnabled(demons)
            label = self.form.labelForField(widget)
            if label is not None:
                label.setEnabled(demons)

    def _place_stats_button(self):
        """Put the statistics button in the row of Run and Cancel, right after Cancel."""
        try:
            outer = self.layout()
            for i in range(outer.count()):
                row = outer.itemAt(i).layout()
                if row is not None and row.indexOf(self.cancel_button) >= 0:
                    row.insertWidget(row.indexOf(self.cancel_button) + 1, self.stats_button)
                    return
        except Exception:  # noqa: BLE001
            pass
        self.form.addRow(self.stats_button)          # fallback: in the settings box

    def update_stats_button(self, *_):
        """Grey the statistics button out until the selected patient(s) and structure(s) have statistics."""
        button = getattr(self, "stats_button", None)
        if button is None:
            return
        structures = structures_of(self.structure_combo.currentData())
        found = False
        for key in list(self.result_combo.currentData() or "A"):
            folder = self.ctx.result_dir(key)
            if not str(folder).strip() or not Path(str(folder)).is_dir():
                continue
            if any(has_statistics(folder, structure) for structure in structures):
                found = True
                break
        button.setEnabled(found)

    def _sync_overlap_limit(self):
        """The overlap limit belongs to the wall volume correction of the Demons methods."""
        spin = getattr(self, "overlap_spin", None)
        volume = getattr(self, "volume_check", None)
        if spin is None or volume is None:
            return
        on = self.source_combo.currentData() != REGISTER_OUTLINE and volume.isChecked()
        spin.setEnabled(on)
        label = self.form.labelForField(spin)
        if label is not None:
            label.setEnabled(on)

    def show_statistics(self, *_):
        """Open the statistics charts of the selected patient(s) and structure(s)."""
        structures = structures_of(self.structure_combo.currentData())
        for key in list(self.result_combo.currentData() or "A"):
            folder = self.ctx.result_dir(key)
            stats = {}
            for structure in structures:
                if str(folder).strip() and Path(str(folder)).is_dir():
                    rows = load_statistics(folder, structure)
                    if rows:
                        stats[structure] = rows
            name = slot_name(self.ctx, key)
            if not stats:
                QMessageBox.information(
                    self, "Displacement statistics",
                    f"No statistics for {name} yet. Run the displacement first; files made by an older version "
                    "are computed again automatically.")
                continue
            title = f"Displacement statistics - {name}"
            try:
                figure = statistics_figure(stats, title)
                png, regions, message = figure_png(figure), panel_regions(figure), ""
            except ImportError:
                png, regions, message = None, [], ("The charts need matplotlib (pip install matplotlib). The values can still "
                                      "be saved as a CSV file with the button below.")
            except Exception as error:  # noqa: BLE001
                png, regions, message = None, [], f"The charts could not be drawn: {error}"
            dialog = StatisticsDialog(self, title, png, stats, message, regions)
            self._stat_dialogs.append(dialog)
            dialog.show()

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
        self.update_stats_button()

    def make_job(self):
        keys = list(self.result_combo.currentData())  # "A", "B" or "AB"
        choice = self.structure_combo.currentData()
        structures = structures_of(choice)
        if self.source_combo.currentData() == REGISTER_OUTLINE and tuple(structures) != (STRUCTURE_LV,):
            raise ValueError("'Contour polar mapping' works for the left ventricle only.\n\n"
                             "Set 'Structures' to LV, or choose a Demons method under 'Displacement method' "
                             "for the right ventricle.")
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
                    self.inverse_check.isChecked(), self.skip_check.isChecked(), structures,
                    self.source_combo.currentData(),
                    bool(getattr(self, "start_check", None) is not None and self.start_check.isChecked()),
                    bool(getattr(self, "diffeo_check", None) is None or self.diffeo_check.isChecked()),
                    bool(getattr(self, "volume_check", None) is None or self.volume_check.isChecked()),
                    (None if getattr(self, "overlap_spin", None) is None or self.overlap_spin.value() >= 1.0
                     else float(self.overlap_spin.value())))

        def job(ctl):
            summary = {}
            for key, folder in folders:
                ctl.check()
                if len(folders) > 1:
                    ctl.log(f"\n===== {slot_name(self.ctx, key)}: {folder} =====")
                summary[key] = run_displacement(ctl, folder, *settings)
            return summary
        return job

    def showEvent(self, event):
        super().showEvent(event)
        self.update_stats_button()           # e.g. after a cancelled run that finished some phases

    def after_success(self, result):
        self.ctx.grid_changed.emit()
        self.update_stats_button()
