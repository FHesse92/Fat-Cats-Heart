"""
Fat Cat's Heart - displacement (polar mapping or feature tracking)
============================================================
Computes how the left ventricle moves from the end-diastolic (ED) phase to every other phase, and saves
lv_displacement.npz beside each phase's lv_3d_grid.npz: a forward ED->phase field on the ED grid and
(optionally) an inverse phase->ED field on the phase grid, in patient-coordinate millimetres.

What is done, in order:
  1. One of two methods:
       Polar mapping: straight from the outlines of the segmentation (no images). In every short-axis
       slice each point keeps its direction from the centre of the cavity and is moved radially so that the
       cavity outline and the outer outline land on the outlines of the other phase.
       Feature tracking: the ED outlines are followed through the cine images from phase to phase (small
       image patches, Lucas-Kanade), back to the ED image; the drift is taken out, the points are put back
       onto your outlines (only the movement along the outline is kept from the images) and the movement
       of the points is spread over the slice (thin-plate spline). Needs the DICOM files.
  2. Smoothing over time: the outlines (polar mapping) or tracked points (feature tracking) of every slice
     are smoothed over the cardiac cycle (treated as a loop), after single-phase jumps have been removed.
  3. Wall volume correction: the heart muscle is nearly incompressible, so the field is corrected until
     the wall keeps its volume, as far as the overlap with the segmentation allows.
The right ventricle is not computed here (yet).

Backend: run_displacement(ctl, ...)
GUI:     DisplacementTab (loaded by Main)
"""

import json

import numpy as np

from pathlib import Path

from scipy.fft import dstn, idstn
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, median_filter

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
    TaskTab,
    calculate_voxel_spacing,
    detect_ed_phase,
    list_lv_phases,
    load_phase,
    slot_name,
)

from Reorganise import RICH_ROLE, RichComboBox, name_html  # drop-down that can colour one word


# ============================================================
# GEOMETRY
# ============================================================

def geometry_from_coordinate_grids(x, y, z):
    """Regular orthogonal geometry (spacing, direction, origin) from saved grids.
    Array order is (slice,row,column)."""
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
                         "volume to a regular orthogonal grid first.")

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
            raise ValueError("Coordinate grid is not sufficiently regular. Resample to a common grid first.")

    return (tuple(float(v) for v in (sx, sy, sz)),
            tuple(float(v) for v in direction_matrix.ravel()),
            tuple(float(v) for v in p0))


# ============================================================
# CONTOUR POLAR MAPPING
# ============================================================

STRUCTURE_LV, STRUCTURE_RV = "lv", "rv"    # (the right ventricle only appears in the statistics charts)

# per structure: segmentation file, displacement file, phase lister, name for messages
STRUCTURE_FILES = {
    STRUCTURE_LV: (NPZ_FILENAME, DISPLACEMENT_FILENAME, list_lv_phases, "left-ventricle"),
}

REGISTER_OUTLINE = "outline"       # stored in the files (the 3D Viewer shows it as the method name)
METHOD_VERSION = 10                # 10: feature tracking with high quality mode (direct matching, smooth motion model)

def load_geometry(grid_dir, phase, filename):
    """Coordinate grids (and the DICOM file names) stored in one phase's segmentation file."""
    with np.load(Path(grid_dir) / f"Phase_{phase + 1:02d}" / filename, allow_pickle=False) as data:
        return {"x": data["grid_x_mm"].copy(), "y": data["grid_y_mm"].copy(),
                "z": data["grid_z_mm"].copy(),
                "source_files": [str(f) for f in data["source_files"]] if "source_files" in data.files else []}


OUTLINE_ANGLES = 90          # directions around the cavity in every slice
OUTLINE_SMOOTH_BINS = 1.5    # the radius around the cavity is smoothed over this many directions
OUTLINE_MIN_RADIUS_MM = 2.0  # a cavity smaller than this (equivalent radius) counts as "no outline"
OUTLINE_FADE_MM = 15.0       # outside the heart the movement fades away over about this distance
OUTLINE_MIN_WALL_MM = 1.5    # thinner than this at ED: no wall in that direction


def segmentation_masks(grid_dir, phase, structure=STRUCTURE_LV):
    """(outer, inner) boolean volumes of the left ventricle in one phase."""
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


TIME_SMOOTHING_MAX = 5.0


def smooth_motions(motions, order, sigma):
    """Smooth the movement over the cardiac cycle. motions: {phase: outline_motion(...)} for every phase
    including the reference (whose motion is the identity); order: the phases in time order, treated as
    a loop. For every slice the centre of the cavity and the cavity and outer radii of the moving phase
    are first cleaned of single-phase jumps (median of 3 neighbouring phases) and then smoothed with a
    Gaussian of width `sigma` (in phases). sigma <= 0 changes nothing. The ED values stay as they are.
    Returns a new dict of motions."""
    if sigma <= 0.0 or len(order) < 3:
        return motions
    out = {p: dict(motions[p]) for p in order}
    for key in ("c_ph", "ri_ph", "ro_ph"):
        stack = np.stack([np.asarray(motions[p][key], dtype=np.float64) for p in order])    # time, slice, ...
        stack = median_filter(stack, size=(3,) + (1,) * (stack.ndim - 1), mode="wrap")
        stack = gaussian_filter1d(stack, float(sigma), axis=0, mode="wrap")
        for index, phase in enumerate(order):
            out[phase][key] = stack[index]
    for phase in order:
        m = out[phase]
        m["ri_ph"] = np.maximum(m["ri_ph"], 0.5)
        collapsed = (m["ro_ed"] - m["ri_ed"]) < 1e-6          # no wall at ED in that direction: stays so
        m["ro_ph"] = np.where(collapsed, m["ri_ph"], np.maximum(m["ro_ph"], m["ri_ph"]))
    return out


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


MAX_FOLDED_PCT = 0.2          # share of heart voxels where the field may fold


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


def quality_text(q, before=None, steps=""):
    """Log text for registration_quality(). With `before` (the same numbers for the field as it came out of the
    method, without the later steps named in `steps`) that line comes first, then the final field."""
    final = (f"cavity overlap {q['dice_cavity']:.3f}, wall+cavity overlap {q['dice_outer']:.3f}, "
             f"folded {q['folded_pct']:.2f} % of the heart (most in slice {q.get('folded_slice', 0) + 1}), "
             f"largest shift {q['max_shift_mm']:.1f} mm (slice {q.get('shift_slice', 0) + 1}), "
             f"wall volume change {q.get('wall_volume_change_pct', 0.0):+.0f} %")
    if before is None:
        return "  check: " + final
    return (f"  check before {steps}: cavity overlap {before['dice_cavity']:.3f}, "
            f"wall+cavity overlap {before['dice_outer']:.3f}, folded {before['folded_pct']:.2f} %\n"
            f"  check of the final field: " + final)


# ============================================================
# FEATURE TRACKING (image based, slice by slice)
# ============================================================
# The outlines of the end-diastolic (ED) phase are followed through the cine images from phase to phase:
# small patches of grey values around points on the cavity outline and on the outer outline are searched
# in the next image (Lucas-Kanade, sub-pixel), the movement is smoothed along each outline weighted by how
# well the patch can be located, and the points are optionally put back onto the outlines of your
# segmentation (only the position ALONG the outline is kept from the images). Going once round the cycle
# brings the points back to the ED image; whatever they have drifted is taken out again.

METHOD_POLAR, METHOD_FEATURE = "outline", "feature"
METHOD_NAMES = {METHOD_POLAR: "Polar mapping", METHOD_FEATURE: "Feature tracking"}
FT_NODES = 120               # points on each outline (cavity and outer) per slice
FT_RING_SIGMA = 3.0          # smoothing of the radial (across the outline) movement along an outline, in points
FT_SMOOTH_DEGREES = 20.0     # default smoothing of the movement ALONG the outline (degrees around the heart)
FT_SMOOTH_SLICES = 1.0       # ... and, with it, between neighbouring slices (in slices)
FT_LOST_MM = 3.0             # a point whose step differs this much from its neighbours' is treated as lost
FT_DIRECT_MAX_MM = 2.0       # direct matching to ED may move a point at most this far from the step-by-step result
FT_BACK_PX = 0.5             # forward-backward matching error (pixels) that halves the trust in a direct match
FT_TIME_HARMONICS = 4        # the circumferential movement over the cardiac cycle: periodic curve of this order
QUALITY_STANDARD, QUALITY_MODEL, QUALITY_HIGH = "standard", "model", "high"
QUALITY_NAMES = {QUALITY_STANDARD: "Standard (step by step, smoothed)",
                 QUALITY_MODEL: "Smooth motion model (recommended)",
                 QUALITY_HIGH: "Smooth motion model + direct matching to ED (experimental, slower)"}
FT_LEVELS, FT_ITERATIONS = 2, 6
FT_MAX_STEP_PX = 2.0         # largest change of one Lucas-Kanade iteration (pixels)
FT_MIN_NODE_GAP_MM = 0.6     # outer points closer than this to a cavity point are left out of the field (no wall there)
FT_SNAP_MAX_MM = 12.0        # (a point further than this from the outline is moved all the way anyway)


def read_cine_volume(source_files):
    """Grey values of one phase: array (slice, row, column), scaled to about 0..1."""
    import pydicom                                   # only feature tracking needs the images
    slices = []
    for filename in source_files:
        ds = pydicom.dcmread(str(filename))
        image = ds.pixel_array.astype(np.float32)
        if image.ndim != 2:
            raise ValueError(f"Expected 2D short-axis DICOM: {filename}")
        slices.append(image * float(getattr(ds, "RescaleSlope", 1.0)) + float(getattr(ds, "RescaleIntercept", 0.0)))
    if len({a.shape for a in slices}) != 1:
        raise ValueError(f"Slice dimensions differ: {sorted({a.shape for a in slices})}")
    volume = np.stack(slices, axis=0)
    scale = float(np.percentile(volume, 99.0))
    return (volume / max(scale, 1e-6)).astype(np.float32)


def _shrink(image):
    """Half-size copy of a 2D image (smoothed first)."""
    return gaussian_filter(image, 1.0)[::2, ::2]


def lk_track(image0, image1, points, window=9, levels=FT_LEVELS, iterations=FT_ITERATIONS, initial=None):
    """Follow `points` (pixels: column, row; array (M, 2)) from image0 to image1 with a pyramidal, windowed
    Lucas-Kanade tracker (Gaussian weighted patch of window x window pixels). Returns the new positions
    (M, 2) and a confidence 0..1 per point (how well the patch can be located: low on a straight edge
    without texture). initial: optional first guess of the shift (M, 2) in pixels."""
    points = np.asarray(points, dtype=np.float64)
    pyramid = [(np.asarray(image0, np.float32), np.asarray(image1, np.float32))]
    for _ in range(levels - 1):
        pyramid.append((_shrink(pyramid[-1][0]), _shrink(pyramid[-1][1])))
    half = (int(window) - 1) // 2
    offs = np.arange(-half, half + 1, dtype=np.float64)
    ox, oy = np.meshgrid(offs, offs)
    ox, oy = ox.ravel(), oy.ravel()
    weight = np.exp(-(ox ** 2 + oy ** 2) / (2.0 * (max(window, 3) / 4.0) ** 2))
    weight /= weight.sum()
    shift = np.zeros_like(points) if initial is None else np.array(initial, dtype=np.float64)
    confidence = np.zeros(len(points))

    def sample(array, x, y):
        return map_coordinates(array, [y, x], order=1, mode="nearest")

    for level in range(levels - 1, -1, -1):
        a0, a1 = pyramid[level]
        a0, a1 = gaussian_filter(a0, 0.8), gaussian_filter(a1, 0.8)
        g1y, g1x = np.gradient(a1)
        scale = 2.0 ** level
        base = points / scale
        shift = shift / scale if level == levels - 1 else shift * 2.0
        x0 = base[:, 0, None] + ox[None, :]
        y0 = base[:, 1, None] + oy[None, :]
        template = sample(a0, x0, y0)
        for _ in range(iterations):
            x1, y1 = x0 + shift[:, 0, None], y0 + shift[:, 1, None]
            error = template - sample(a1, x1, y1)
            gx, gy = sample(g1x, x1, y1), sample(g1y, x1, y1)
            gxx, gxy, gyy = (weight * gx * gx).sum(1), (weight * gx * gy).sum(1), (weight * gy * gy).sum(1)
            bx, by = (weight * gx * error).sum(1), (weight * gy * error).sum(1)
            ridge = 0.03 * max(float(np.median(gxx + gyy)), 1e-9) * 0.5 + 1e-9
            gxx, gyy = gxx + ridge, gyy + ridge
            det = gxx * gyy - gxy * gxy
            dx = (gyy * bx - gxy * by) / det
            dy = (-gxy * bx + gxx * by) / det
            step = np.hypot(dx, dy)
            limit = np.where(step > FT_MAX_STEP_PX, FT_MAX_STEP_PX / np.maximum(step, 1e-12), 1.0)
            shift = shift + np.stack([dx * limit, dy * limit], axis=1)
        trace = gxx + gyy - 2.0 * ridge
        lam_min = 0.5 * (trace - np.sqrt(np.maximum((gxx - gyy) ** 2 + 4.0 * gxy * gxy, 0.0)))
        lam_min = np.maximum(lam_min, 0.0) + 0.0
    reference = max(float(np.median(lam_min)), 1e-12)
    confidence = lam_min / (lam_min + reference)
    return points + shift, confidence


def smooth_along_rings(steps, confidence, n_ring, sigma=FT_RING_SIGMA):
    """Smooth the movement of the points of an outline along that outline, weighted by confidence.
    steps (M, 2) with M = 2 * n_ring: the first n_ring points are the cavity outline, the rest the outer one
    (each a closed curve in angular order)."""
    out = np.empty_like(steps)
    for ring in (slice(0, n_ring), slice(n_ring, 2 * n_ring)):
        w = np.maximum(confidence[ring], 1e-3)
        num = gaussian_filter1d(steps[ring] * w[:, None], sigma, axis=0, mode="wrap")
        den = gaussian_filter1d(w, sigma, axis=0, mode="wrap")
        out[ring] = num / den[:, None]
    return out


def denoise_steps(pos, step, conf, valid, n_ring=FT_NODES, sigma_n=FT_RING_SIGMA, sigma_t=None, sigma_z=0.0,
                  lost_mm=FT_LOST_MM):
    """Clean up the movement of all tracked points in one phase step.
    pos, step: (slice, 2 * n_ring, 2) in mm (positions before the step, the step itself); conf (slice, 2 * n_ring);
    valid (slice,) bool. In every outline:
      1. points whose step differs from the median of their neighbours by more than lost_mm are 'lost' and get
         that median instead;
      2. the step is split into the part across the outline (radial: well determined by the edge) and the part
         along it (circumferential: only weakly determined, the aperture problem);
      3. the radial part is smoothed along the outline with sigma_n points, the circumferential part with the
         larger sigma_t points (default sigma_n) and, when sigma_z > 0, also between neighbouring slices.
    Returns (smoothed step, number of lost points, number of points)."""
    sigma_t = sigma_n if sigma_t is None else max(float(sigma_t), 1e-6)
    nz, total = step.shape[0], step.shape[1]
    tangential = np.zeros((nz, total))
    weights = np.zeros((nz, total))
    radial = np.zeros((nz, total))
    tangents = np.zeros_like(step)
    lost = count = 0
    slices = [k for k in range(nz) if valid[k]]
    for k in slices:
        for ring in (slice(0, n_ring), slice(n_ring, 2 * n_ring)):
            p, st = pos[k, ring], step[k, ring].copy()
            t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
            t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            n = np.stack([-t[:, 1], t[:, 0]], axis=1)
            near = median_filter(st, size=(7, 1), mode="wrap")
            bad = np.linalg.norm(st - near, axis=1) > lost_mm
            st[bad] = near[bad]
            lost += int(bad.sum())
            count += len(bad)
            w = np.maximum(conf[k, ring], 1e-3) * np.where(bad, 0.1, 1.0)
            for target, direction, sigma in ((radial, n, sigma_n), (tangential, t, sigma_t)):
                value = (st * direction).sum(axis=1)
                target[k, ring] = (gaussian_filter1d(value * w, sigma, mode="wrap")
                                   / np.maximum(gaussian_filter1d(w, sigma, mode="wrap"), 1e-9))
            weights[k, ring] = w
            tangents[k, ring] = t
    if sigma_z > 0 and len(slices) > 1:                       # circumferential movement between slices
        idx = np.asarray(slices)
        num = gaussian_filter1d(tangential[idx] * weights[idx], sigma_z, axis=0, mode="nearest")
        den = gaussian_filter1d(weights[idx], sigma_z, axis=0, mode="nearest")
        tangential[idx] = num / np.maximum(den, 1e-9)
    out = np.zeros_like(step)
    for k in slices:
        normal = np.stack([-tangents[k, :, 1], tangents[k, :, 0]], axis=1)
        out[k] = tangential[k][:, None] * tangents[k] + radial[k][:, None] * normal
    return out, lost, count


def signed_distance(mask, sx, sy):
    """Signed distance (mm, positive outside) to the edge of a 2D mask, lightly smoothed."""
    from scipy.ndimage import distance_transform_edt
    mask = np.asarray(mask, dtype=bool)
    sd = distance_transform_edt(~mask, sampling=(sy, sx)) - distance_transform_edt(mask, sampling=(sy, sx))
    return gaussian_filter(sd.astype(np.float32), 1.0)


def snap_to_outline(points_mm, sd, sx, sy, rounds=2):
    """Move points (mm: X, Y; (M, 2)) onto the zero line of a signed distance map: only the part of the position
    across the outline is changed, the position along it is kept."""
    p = np.asarray(points_mm, dtype=np.float64).copy()
    gy, gx = np.gradient(sd, sy, sx)
    for _ in range(rounds):
        coords = [p[:, 1] / sy, p[:, 0] / sx]
        d = map_coordinates(sd, coords, order=1, mode="nearest")
        nx_ = map_coordinates(gx, coords, order=1, mode="nearest")
        ny_ = map_coordinates(gy, coords, order=1, mode="nearest")
        norm = np.hypot(nx_, ny_)
        ok = norm > 0.3
        move = np.where(ok, d / np.maximum(norm, 1e-9) ** 2, 0.0)
        p[:, 0] -= move * nx_
        p[:, 1] -= move * ny_
    return p


def ed_nodes(ed_inner, ed_outer, sx, sy, sz):
    """Points on the ED cavity outline and outer outline of every slice, in angular order (the same angles
    for both): dict with x (nz, 2*FT_NODES, 2) in mm (X, Y), valid (nz,), weight (nz,) (fading outside the heart)."""
    ed_inner, ed_outer = np.asarray(ed_inner, bool), np.asarray(ed_outer, bool) | np.asarray(ed_inner, bool)
    nz = ed_inner.shape[0]
    theta = np.arange(FT_NODES) * (2.0 * np.pi / FT_NODES)
    min_area = np.pi * OUTLINE_MIN_RADIUS_MM ** 2
    has = np.array([m.sum() * sx * sy >= min_area for m in ed_inner])
    if not has.any():
        raise ValueError("the reference phase has no cavity outline")
    nodes = np.full((nz, 2 * FT_NODES, 2), np.nan)
    for k in np.nonzero(has)[0]:
        rows, cols = np.nonzero(ed_inner[k])
        centre = np.array([cols.mean() * sx, rows.mean() * sy])
        ri = np.maximum(_ray_radii(ed_inner[k], centre, sx, sy, theta), 0.5)
        ro = np.maximum(_ray_radii(ed_outer[k], centre, sx, sy, theta), ri)
        direction = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        nodes[k, :FT_NODES] = centre + ri[:, None] * direction
        nodes[k, FT_NODES:] = centre + ro[:, None] * direction
    heart = np.nonzero(has)[0]
    weight = np.ones(nz)
    for k in range(nz):
        if k < heart.min() or k > heart.max():
            gap = (heart.min() - k) if k < heart.min() else (k - heart.max())
            weight[k] = max(0.0, 1.0 - gap * sz / OUTLINE_FADE_MM)
    return {"x": nodes, "valid": has, "weight": weight}


def _in_polygon(px, py, polygon):
    """Even-odd test: which of the points (px, py) lie inside the closed polygon (M, 2)."""
    inside = np.zeros(px.shape, dtype=bool)
    x1, y1 = polygon[:, 0], polygon[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    for a, b, c, d in zip(x1, y1, x2, y2):
        crosses = ((b > py) != (d > py)) & (px < (c - a) * (py - b) / (d - b + 1e-12) + a)
        inside ^= crosses
    return inside


def track_displacement(track, shape, sx, sy, direction, inverse=False):
    """Displacement field (z, y, x, 3; mm, patient axes) from tracked outline points. Forward: on the ED
    grid, ED -> phase; inverse=True: on the phase grid, phase -> ED. In every slice the movement of the points on the
    two outlines is spread over the slice with a thin-plate spline, so the points move exactly as tracked,
    sliding along the outline included. Outside the heart the movement fades away. Slices without a cavity
    take the movement of the nearest slice with one (fading). There is no movement across slices."""
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree
    nz, ny, nx = shape
    D = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    src, dst = (track["y"], track["x"]) if inverse else (track["x"], track["y"])
    X, Y = np.meshgrid(np.arange(nx) * sx, np.arange(ny) * sy)
    slice_fields = {}
    for k in np.nonzero(track["valid"])[0]:
        a, b = src[k], dst[k]
        good = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        inner, outer = a[:FT_NODES], a[FT_NODES:]
        gap = cKDTree(inner[good[:FT_NODES]]).query(outer)[0] if good[:FT_NODES].any() else np.full(FT_NODES, np.inf)
        keep = good.copy()
        keep[FT_NODES:] &= gap >= FT_MIN_NODE_GAP_MM
        if keep.sum() < 6:
            continue
        nodes_a, values = a[keep], (b - a)[keep]
        rbf = RBFInterpolator(nodes_a, values, kernel="thin_plate_spline", smoothing=0.05)
        low = np.maximum(np.floor(nodes_a.min(axis=0) - 30.0) / np.array([sx, sy]), 0).astype(int)
        high = np.minimum(np.ceil((nodes_a.max(axis=0) + 30.0) / np.array([sx, sy])).astype(int) + 1, [nx, ny])
        xs, ys = X[low[1]:high[1], low[0]:high[0]], Y[low[1]:high[1], low[0]:high[0]]
        pts = np.stack([xs.ravel(), ys.ravel()], axis=1)
        move = rbf(pts)
        ring = a[FT_NODES:][good[FT_NODES:]]
        outside = ~_in_polygon(pts[:, 0], pts[:, 1], ring) if len(ring) >= 3 else np.ones(len(pts), bool)
        dist = cKDTree(ring).query(pts)[0] if len(ring) else np.zeros(len(pts))
        fade = np.where(outside, np.exp(-(dist / OUTLINE_FADE_MM) ** 2), 1.0)
        move = move * fade[:, None]
        full = np.zeros((ny, nx, 2))
        full[low[1]:high[1], low[0]:high[0]] = move.reshape(xs.shape + (2,))
        slice_fields[k] = full
    if not slice_fields:
        raise ValueError("no slice has enough tracked points")
    have = np.array(sorted(slice_fields))
    field = np.zeros((nz, ny, nx, 3), dtype=np.float32)
    for k in range(nz):
        weight = float(track["weight"][k])
        if weight <= 0.0:
            continue
        if k in slice_fields:
            ux, uy = slice_fields[k][..., 0], slice_fields[k][..., 1]
        else:
            near = have[np.argmin(np.abs(have - k))]
            ux, uy = slice_fields[near][..., 0] * weight, slice_fields[near][..., 1] * weight
        field[k] = (ux[..., None] * D[:, 0] + uy[..., None] * D[:, 1]).astype(np.float32)
    return field


def smooth_tracks(tracks, order, sigma):
    """Smooth the tracked positions over the cardiac cycle (loop) like smooth_motions: median of 3 neighbouring
    phases, then a Gaussian. tracks: {phase: track} for every phase including the reference (y = x)."""
    if sigma <= 0.0 or len(order) < 3:
        return tracks
    stack = np.stack([np.asarray(tracks[p]["y"], dtype=np.float64) for p in order])
    ok = np.isfinite(stack).all(axis=0)
    filled = np.where(np.isfinite(stack), stack, 0.0)
    filtered = median_filter(filled, size=(3, 1, 1, 1), mode="wrap")
    filtered = gaussian_filter1d(filtered, float(sigma), axis=0, mode="wrap")
    out = {p: dict(tracks[p]) for p in order}
    for index, phase in enumerate(order):
        out[phase]["y"] = np.where(ok, filtered[index], np.nan)
    return out


def direct_refine(ctl, order, results, ed, images_of, spacing_xy, window, progress=None):
    """Step 2 of high quality: the step-by-step result of every phase is checked and corrected by matching the ED
    image directly with that phase (starting from the step-by-step position, so no errors pile up over 50 steps).
    A direct match is trusted only as far as it agrees with a match back from the phase to ED (forward-backward
    check) and stays within FT_DIRECT_MAX_MM of the step-by-step position.
    Returns ({phase: refined positions}, {phase: weight (slice, M) 0..1}, share of trusted points)."""
    sx, sy = spacing_xy
    px = np.array([sx, sy])
    ref = order[0]
    ed_image = np.array(images_of(ref), copy=True)
    refined, weights = {}, {}
    trusted = total = 0
    for n, phase in enumerate(order[1:], start=1):
        ctl.check()
        if progress:
            progress(n, len(order) - 1)
        image = images_of(phase)
        y = results[phase].copy()
        w = np.zeros(y.shape[:2])
        for k in np.nonzero(ed["valid"])[0]:
            x_px, y_px = ed["x"][k] / px, results[phase][k] / px
            direct, conf = lk_track(ed_image[k], image[k], x_px, window, initial=y_px - x_px)
            back, _ = lk_track(image[k], ed_image[k], direct, window, initial=x_px - direct)
            error = np.linalg.norm(back - x_px, axis=1)                         # pixels
            trust = np.exp(-(error / FT_BACK_PX) ** 2) * conf / (conf + 0.25)
            move = (direct - y_px) * px                                         # mm
            trust = np.where(np.linalg.norm(move, axis=1) > FT_DIRECT_MAX_MM, 0.0, trust)
            y[k] = results[phase][k] + trust[:, None] * move
            w[k] = trust
            trusted += int((trust > 0.5).sum())
            total += len(trust)
        refined[phase], weights[phase] = y, w
    return refined, weights, trusted / max(total, 1)


def _fourier_basis(angle, order):
    columns = [np.ones_like(angle)]
    for m in range(1, order + 1):
        columns += [np.cos(m * angle), np.sin(m * angle)]
    return np.stack(columns, axis=1)


def fit_motion_model(results, weights, order, ed, harmonics=3, sigma_z=FT_SMOOTH_SLICES, time_harmonics=FT_TIME_HARMONICS,
                     n_ring=FT_NODES):
    """Step 1 of high quality: the movement ALONG the wall is replaced by a smooth model.
    For every slice and each of the two outlines the circumferential movement of the points (relative to the ED
    outline) is fitted, weighted by how well each point was tracked, with a few harmonics around the ring
    (constant = twist, then waves of 1, 2 ... cycles around the heart); the harmonic coefficients are then smoothed
    between neighbouring slices and fitted over the cardiac cycle with a periodic curve that is zero at ED.
    The movement across the wall (radial) is left as tracked. order: phases starting with ED.
    Returns {phase: new positions}."""
    x = ed["x"]
    nz = x.shape[0]
    valid = np.nonzero(ed["valid"])[0]
    angle = np.arange(n_ring) * (2.0 * np.pi / n_ring)
    basis = _fourier_basis(angle, int(harmonics))
    n_coef = basis.shape[1]
    phases = order[1:]
    n_ph = len(phases)
    coef = np.zeros((n_ph, nz, 2, n_coef))                      # phase, slice, ring (cavity, outer), coefficient
    support = np.zeros((n_ph, nz, 2))
    er = np.zeros_like(x)
    et = np.zeros_like(x)
    radial = {p: np.zeros(x.shape[:2]) for p in phases}
    for k in valid:
        for r, ring in enumerate((slice(0, n_ring), slice(n_ring, 2 * n_ring))):
            centre = x[k, ring].mean(axis=0)
            vec = x[k, ring] - centre
            er[k, ring] = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
            et[k, ring] = np.stack([-er[k, ring][:, 1], er[k, ring][:, 0]], axis=1)
    for i, phase in enumerate(phases):
        d = results[phase] - x
        for k in valid:
            for r, ring in enumerate((slice(0, n_ring), slice(n_ring, 2 * n_ring))):
                tau = (d[k, ring] * et[k, ring]).sum(axis=1)
                radial[phase][k, ring] = (d[k, ring] * er[k, ring]).sum(axis=1)
                w = np.maximum(weights[phase][k, ring], 0.02)
                A = basis * w[:, None]
                ridge = 1e-3 * np.eye(n_coef) * w.sum()
                coef[i, k, r] = np.linalg.solve(A.T @ basis + ridge, A.T @ tau)
                support[i, k, r] = w.sum()
    if sigma_z > 0 and len(valid) > 1:                          # between neighbouring slices
        for i in range(n_ph):
            for r in range(2):
                w = support[i, valid, r][:, None]
                num = gaussian_filter1d(coef[i, valid, r] * w, sigma_z, axis=0, mode="nearest")
                den = gaussian_filter1d(w, sigma_z, axis=0, mode="nearest")
                coef[i, valid, r] = num / np.maximum(den, 1e-9)
    if n_ph >= 4:                                               # over the cycle: periodic curve, zero at ED
        K = int(min(time_harmonics, max((n_ph + 1) // 2 - 1, 1)))
        phase_angle = 2.0 * np.pi * np.arange(1, n_ph + 1) / (n_ph + 1)
        series = _fourier_basis(np.r_[0.0, phase_angle], K)      # ED (angle 0) is the first sample
        for k in valid:
            for r in range(2):
                w = np.r_[10.0 * support[:, k, r].max(), support[:, k, r]]
                A = series * w[:, None]
                ridge = 1e-6 * np.eye(series.shape[1]) * w.sum()
                values = np.vstack([np.zeros((1, n_coef)), coef[:, k, r]])
                fit = np.linalg.solve(A.T @ series + ridge, A.T @ values)
                coef[:, k, r] = (series @ fit)[1:]
    out = {}
    for i, phase in enumerate(phases):
        y = results[phase].copy()
        for k in valid:
            for r, ring in enumerate((slice(0, n_ring), slice(n_ring, 2 * n_ring))):
                tau = basis @ coef[i, k, r]
                y[k, ring] = x[k, ring] + tau[:, None] * et[k, ring] + radial[phase][k, ring][:, None] * er[k, ring]
        out[phase] = y
    return out


def track_cycle(ctl, phases, ref_phase, ed, images_of, masks_of, spacing_xy, window, snap, drift, smooth_deg=FT_SMOOTH_DEGREES,
                quality=QUALITY_STANDARD, harmonics=3, progress=None):
    """Follow the ED outline points through every phase and back to the ED image. images_of(phase) -> (slice, row,
    column) grey values; masks_of(phase) -> (outer, inner). smooth_deg: smoothing of the movement along the outlines
    (degrees; 0 = only the basic smoothing, no smoothing between slices). quality model: the smooth motion model with
    `harmonics` harmonics (fit_motion_model); quality high: plus direct matching to the ED image (direct_refine).
    Returns ({phase: y (nz, M, 2) mm}, info)."""
    sx, sy = spacing_xy
    nz = ed["x"].shape[0]
    start = phases.index(ref_phase)
    order = phases[start:] + phases[:start]                   # ED, then the following phases around the cycle
    sequence = order[1:] + [ref_phase]                        # ... and back to ED (closing the loop)
    current = ed["x"].copy()
    results = {}
    previous_image = images_of(ref_phase)
    n_ring = FT_NODES
    min_area = np.pi * OUTLINE_MIN_RADIUS_MM ** 2
    confidences = []
    degrees_per_node = 360.0 / FT_NODES
    sigma_t = None if smooth_deg <= 0 else max(float(smooth_deg) / degrees_per_node, FT_RING_SIGMA)
    sigma_z = 0.0 if smooth_deg <= 0 else FT_SMOOTH_SLICES
    lost_total = points_total = 0
    for n, phase in enumerate(sequence):
        ctl.check()
        if progress:
            progress(n, len(sequence))
        image = images_of(phase)
        outer_m, inner_m = masks_of(phase)
        moved = current.copy()
        raw_step = np.zeros_like(current)
        conf_all = np.ones(current.shape[:2])
        px = np.array([sx, sy])
        for k in np.nonzero(ed["valid"])[0]:
            new_px, conf = lk_track(previous_image[k], image[k], current[k] / px, window)
            raw_step[k] = (new_px - current[k] / px) * px
            conf_all[k] = conf
            confidences.append(float(np.median(conf)))
        step, lost, count = denoise_steps(current, raw_step, conf_all, ed["valid"], n_ring, FT_RING_SIGMA, sigma_t, sigma_z)
        lost_total += lost
        points_total += count
        for k in np.nonzero(ed["valid"])[0]:
            moved[k] = current[k] + step[k]
            if snap:
                has_cavity = inner_m[k].sum() * sx * sy >= min_area
                if has_cavity:
                    moved[k, :n_ring] = snap_to_outline(moved[k, :n_ring], signed_distance(inner_m[k], sx, sy), sx, sy)
                if (outer_m[k] | inner_m[k]).any():
                    moved[k, n_ring:] = snap_to_outline(moved[k, n_ring:],
                                                        signed_distance(outer_m[k] | inner_m[k], sx, sy), sx, sy)
        current = moved
        previous_image = image
        results[phase] = current.copy()
    closing = results.pop(ref_phase)                           # where the points are after a whole cycle
    drift_mm = np.linalg.norm(closing - ed["x"], axis=-1)
    info = {"median_mm": float(np.nanmedian(drift_mm)), "largest_mm": float(np.nanmax(drift_mm)),
            "lost_pct": 100.0 * lost_total / max(points_total, 1), "corrected": bool(drift)}
    if drift:
        offset = closing - ed["x"]
        offset, _, _ = denoise_steps(ed["x"], np.nan_to_num(offset), np.ones(offset.shape[:2]), ed["valid"], n_ring,
                                     FT_RING_SIGMA, sigma_t, sigma_z, lost_mm=3.0 * FT_LOST_MM)   # the drift itself is noisy
        total = len(sequence)
        for index, phase in enumerate(order[1:], start=1):
            results[phase] = results[phase] - offset * (index / total)
            if snap:
                outer_m, inner_m = masks_of(phase)
                for k in np.nonzero(ed["valid"])[0]:
                    if inner_m[k].sum() * sx * sy >= min_area:
                        results[phase][k, :n_ring] = snap_to_outline(
                            results[phase][k, :n_ring], signed_distance(inner_m[k], sx, sy), sx, sy)
                    if (outer_m[k] | inner_m[k]).any():
                        results[phase][k, n_ring:] = snap_to_outline(
                            results[phase][k, n_ring:], signed_distance(outer_m[k] | inner_m[k], sx, sy), sx, sy)
    if quality in (QUALITY_MODEL, QUALITY_HIGH) and len(order) > 2:
        if quality == QUALITY_HIGH:
            ctl.log("Matching the ED image directly with every phase (forward-backward checked) ...")
            refined, trust, share = direct_refine(
                ctl, order, results, ed, images_of, (sx, sy), window,
                progress=(lambda i, n_total: progress(i, n_total)) if progress else None)
            info["trusted_pct"] = 100.0 * share
            ctl.log(f"  direct matches trusted for {100.0 * share:.0f} % of the points "
                    "(the others keep the step-by-step result)")
        else:
            refined = {p: results[p] for p in order[1:]}
            trust = {p: np.ones(results[p].shape[:2]) for p in order[1:]}
        ctl.log(f"  fitting the circumferential movement with {int(harmonics)} harmonics around the heart, "
                f"between slices and over the cycle ...")
        model = fit_motion_model(refined, trust, order, ed, int(harmonics), sigma_z)
        for phase in order[1:]:
            results[phase] = model[phase]
            if snap:
                outer_m, inner_m = masks_of(phase)
                for k in np.nonzero(ed["valid"])[0]:
                    if inner_m[k].sum() * sx * sy >= min_area:
                        results[phase][k, :n_ring] = snap_to_outline(
                            results[phase][k, :n_ring], signed_distance(inner_m[k], sx, sy), sx, sy)
                    if (outer_m[k] | inner_m[k]).any():
                        results[phase][k, n_ring:] = snap_to_outline(
                            results[phase][k, n_ring:], signed_distance(outer_m[k] | inner_m[k], sx, sy), sx, sy)
    return results, info


def run_displacement(ctl, grid_dir, reference=None, compute_inverse=True, skip_existing=True,
                     keep_wall_volume=True, max_overlap_loss=0.05, time_smoothing=1.0,
                     method=METHOD_POLAR, ft_snap=True, ft_drift=True, ft_window=9, ft_smooth=FT_SMOOTH_DEGREES,
                     ft_quality=QUALITY_MODEL, ft_harmonics=3):
    """Displacement of the left ventricle: ED (reference) -> every other phase, forward and inverse,
    saved as lv_displacement.npz in every phase folder.

    method: METHOD_POLAR (contour polar mapping, from the outlines only) or METHOD_FEATURE (the outlines are
    tracked through the cine images). Feature tracking options: ft_snap puts the tracked points back onto
    the outlines of the segmentation (only the position along the outline stays from the images), ft_drift
    takes out the drift after one round of the cardiac cycle, ft_window is the size of the tracked patch (pixels),
    ft_smooth the smoothing of the movement along the wall (degrees around the heart; 0 = basic only),
    ft_quality: QUALITY_STANDARD (step by step), QUALITY_MODEL (the movement along the wall replaced by a smooth
    model with ft_harmonics harmonics around the heart: much smoother circumferential strain) or QUALITY_HIGH
    (the model plus direct matching to the ED image; experimental, it did not help in synthetic tests).

    reference: the ED phase (None: the phase with the largest cavity).
    keep_wall_volume: correct the field so that the wall keeps its volume (incompressible muscle).
    max_overlap_loss: that correction may only cost this much overlap (Dice) with the segmentation
    (None: no limit).
    time_smoothing: width (in phases) of the smoothing of the outlines over the cardiac cycle; 0 = off."""
    grid_dir = Path(grid_dir)
    structure = STRUCTURE_LV
    seg_file, out_name, lister, name = STRUCTURE_FILES[structure]
    phases = lister(grid_dir)
    if not phases:
        raise FileNotFoundError(f"No {name} phases in {grid_dir}. Run Segment (LV) first.")
    time_smoothing = max(0.0, float(time_smoothing))

    if reference is not None:
        ref_phase = int(reference)
    else:
        ref_phase, volumes, smooth = detect_ed_phase(grid_dir, phases)
        ctl.log("LV cavity volume by phase (mm^3):")
        for phase, volume, filtered in zip(phases, volumes, smooth):
            marker = "  <-- AUTO ED" if phase == ref_phase else ""
            ctl.log(f"  Phase {phase + 1:02d}: {volume:,.1f} (smoothed {filtered:,.1f}){marker}")
    if ref_phase not in phases:
        raise ValueError(f"Reference phase {ref_phase + 1} is not available for the {name} result.")
    ctl.log(f"LV end-diastolic reference phase: {ref_phase + 1:02d}")

    ctl.log(f"Displacement.py version {METHOD_VERSION}, loaded from {Path(__file__).resolve()}")
    volume_text = "yes" if keep_wall_volume else "NO"
    if keep_wall_volume and max_overlap_loss is not None:
        volume_text += f" (largest overlap loss allowed {float(max_overlap_loss):.2f})"
    if method not in METHOD_NAMES:
        raise ValueError(f"Unknown displacement method {method!r}")
    ft_window = int(ft_window) | 1                               # odd patch size
    ft_smooth = max(0.0, float(ft_smooth))
    ft_quality = ft_quality if ft_quality in QUALITY_NAMES else QUALITY_MODEL
    ft_harmonics = int(min(max(int(ft_harmonics), 1), 8))
    method_text = METHOD_NAMES[method]
    if method == METHOD_FEATURE:
        method_text += (f" (patch {ft_window} px; outlines kept: {'yes' if ft_snap else 'no'}; "
                        f"drift taken out: {'yes' if ft_drift else 'no'}; "
                        f"smoothing along the wall: {'basic only' if ft_smooth <= 0 else f'{ft_smooth:g} deg'}; "
                        + ("quality: standard)" if ft_quality == QUALITY_STANDARD else
                           f"motion model with {ft_harmonics} harmonics" + (
                               ", direct matching to ED)" if ft_quality == QUALITY_HIGH else ")")))
    ctl.log(f"Settings: {method_text}; "
            f"smoothing over time: {'NO' if time_smoothing <= 0 else f'{time_smoothing:g} phases'}; "
            f"wall volume kept constant: {volume_text}")

    try:                                               # the wall volume of the segmentation itself
        wall_mm3, _cavity = mask_volume_table(grid_dir, phases, structure)
        if wall_mm3.max() > 0:
            ref_index = phases.index(ref_phase)
            ctl.log("LV wall volume of the segmentation by phase (mm^3, % of the ED value):")
            for phase, value in zip(phases, wall_mm3):
                ctl.log(f"  Phase {phase + 1:02d}: {value:,.1f} ({100.0 * value / max(wall_mm3[ref_index], 1e-9):.0f} %)")
            ctl.log("  (a muscle volume that changes a lot between phases means the wall segmentation is not "
                    "consistent, or that muscle moves through the slices)")
    except Exception as error:  # noqa: BLE001
        ctl.log(f"  wall volume table skipped ({error})")

    geometry = load_geometry(grid_dir, ref_phase, seg_file)
    spacing, direction, origin = geometry_from_coordinate_grids(geometry["x"], geometry["y"], geometry["z"])
    ed_outer, ed_inner = segmentation_masks(grid_dir, ref_phase, structure)
    ed_masks = (ed_outer, ed_inner)
    shape = np.shape(ed_inner)
    sx, sy, sz = (float(v) for v in spacing)
    ref = {"spacing": spacing, "direction": direction, "origin": origin}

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

    # The movement of every phase depends on its neighbours in time (smoothing), so the fingerprint
    # covers the segmentation files of ALL phases.
    digest = hashlib.sha1()
    digest.update(f"ref{ref_phase}".encode())
    for p in phases:
        digest.update(f"{p}|{content_hash(grid_dir / f'Phase_{p + 1:02d}' / seg_file)}".encode())
    sig = "v3:" + digest.hexdigest()

    meta = dict(reference_phase=np.int32(ref_phase), method_version=np.int32(METHOD_VERSION),
                wall_volume_kept=np.bool_(bool(keep_wall_volume)),
                max_overlap_loss=np.float64(-1.0 if max_overlap_loss is None else float(max_overlap_loss)),
                time_smoothing=np.float64(time_smoothing), has_inverse=np.bool_(compute_inverse),
                register_on=np.asarray(method), ft_snap=np.bool_(bool(ft_snap)),
                ft_drift=np.bool_(bool(ft_drift)), ft_window=np.int32(ft_window), ft_smooth=np.float64(ft_smooth),
                ft_quality=np.asarray(ft_quality), ft_harmonics=np.int32(ft_harmonics),
                source_signature=np.asarray(sig))

    def stale_reason(path):
        """None when the file is up to date, otherwise why it has to be computed again."""
        if not path.is_file():
            return "no file yet"
        try:
            with np.load(path, allow_pickle=False) as d:
                if "source_signature" not in d or "method_version" not in d:
                    return "file made by an older version"
                if int(d["method_version"]) != METHOD_VERSION:
                    return "file made by an older version (a different method)"
                if "stats_json" not in d:
                    return "no statistics stored yet (for the charts)"
                if str(d["source_signature"]) != sig:
                    return "a segmentation changed since it was computed"
                if not (np.allclose(d["spacing"], spacing) and np.allclose(d["origin"], origin)):
                    return "image grid differs from the stored one"
                if int(d["reference_phase"]) != ref_phase:
                    return f"stored reference phase is {int(d['reference_phase']) + 1:02d}, now {ref_phase + 1:02d}"
                if str(d["register_on"]) != method:
                    return "the displacement method changed"
                if method == METHOD_FEATURE and (bool(d["ft_snap"]) != bool(ft_snap) or bool(d["ft_drift"]) != bool(ft_drift)
                                                 or int(d["ft_window"]) != ft_window
                                                 or abs(float(d["ft_smooth"]) - ft_smooth) > 1e-9
                                                 or str(d["ft_quality"]) != ft_quality
                                                 or (ft_quality != QUALITY_STANDARD and int(d["ft_harmonics"]) != ft_harmonics)):
                    return "a feature tracking setting changed"
                if bool(d["wall_volume_kept"]) != bool(keep_wall_volume):
                    return "the wall volume setting changed"
                wanted_limit = -1.0 if max_overlap_loss is None else float(max_overlap_loss)
                if keep_wall_volume and abs(float(d["max_overlap_loss"]) - wanted_limit) > 1e-9:
                    return "the overlap limit of the wall volume correction changed"
                if abs(float(d["time_smoothing"]) - time_smoothing) > 1e-9:
                    return "the smoothing over time changed"
                if compute_inverse and "inverse_displacement" not in d:
                    return "inverse fields are missing"
        except Exception as error:  # noqa: BLE001
            return f"file could not be read ({error})"
        return None

    out_paths = {p: grid_dir / f"Phase_{p + 1:02d}" / out_name for p in phases}
    todo = []
    for phase in phases:
        if phase == ref_phase:
            continue
        reason = stale_reason(out_paths[phase]) if skip_existing else "recomputing everything"
        if reason is None:
            ctl.log(f"LV phase {phase + 1:02d}: up to date, skipped")
        else:
            if skip_existing:
                ctl.log(f"LV phase {phase + 1:02d}: computing again ({reason})")
            todo.append(phase)

    def write_reference():
        zero = np.zeros((*shape, 3), dtype=np.float32)
        extra = {}
        if compute_inverse:
            extra = dict(inverse_displacement=zero.copy(), inverse_magnitude=np.zeros(shape, dtype=np.float32),
                         inverse_spacing=np.asarray(spacing), inverse_direction=np.asarray(direction),
                         inverse_origin=np.asarray(origin))
        np.savez_compressed(out_paths[ref_phase], displacement=zero, magnitude=np.zeros(shape, dtype=np.float32),
                            spacing=np.asarray(spacing), direction=np.asarray(direction),
                            origin=np.asarray(origin), **extra, **meta)
        ctl.log(f"LV phase {ref_phase + 1:02d}: reference (zero displacement)")

    write_reference()
    if not todo:
        ctl.progress(1, 1)
        ctl.log("\nEverything is up to date.")
        return {"reference": ref_phase, "references": {structure: ref_phase}}

    # ---- pass 1: the movement of every phase (outlines or tracked points), then the smoothing over time ----
    flagged, all_stats = [], []
    total = len(phases) + len(todo)
    masks_cache = {ref_phase: (ed_outer, ed_inner)}

    def masks_of(phase):
        if phase not in masks_cache:
            masks_cache.clear()
            masks_cache[ref_phase] = (ed_outer, ed_inner)
            masks_cache[phase] = segmentation_masks(grid_dir, phase, structure)
        return masks_cache[phase]

    for n, phase in enumerate(phases):                 # every phase must lie on the grid of the reference
        if phase == ref_phase:
            continue
        ctl.check()
        moving = load_geometry(grid_dir, phase, seg_file)
        m_spacing, m_direction, m_origin = geometry_from_coordinate_grids(moving["x"], moving["y"], moving["z"])
        if not (np.allclose(m_spacing, spacing, atol=1e-3) and np.allclose(m_direction, direction, atol=1e-3)
                and np.allclose(m_origin, origin, atol=1e-2) and np.shape(moving["x"]) == shape):
            raise ValueError(f"Phase {phase + 1:02d} lies on a different image grid than the reference phase "
                             f"{ref_phase + 1:02d}; the displacement needs the same grid in every phase.")

    if method == METHOD_FEATURE:
        ed_pts = ed_nodes(ed_inner, ed_outer, sx, sy, sz)
        sources = {p: load_geometry(grid_dir, p, seg_file)["source_files"] for p in phases}
        missing = [p for p in phases if len(sources[p]) != shape[0]]
        if missing:
            raise ValueError("Feature tracking needs the DICOM files of every slice, but the segmentation of phase "
                             f"{missing[0] + 1:02d} does not list {shape[0]} image files. Run Segment again on the "
                             "current files, or use polar mapping.")
        image_state = {}

        def images_of(phase):
            if phase not in image_state:
                image_state.clear()
                try:
                    volume = read_cine_volume(sources[phase])
                except Exception as error:  # noqa: BLE001
                    raise ValueError(f"Feature tracking could not read the images of phase {phase + 1:02d}: {error}. "
                                     "The DICOM files must still be where Segment found them.") from error
                if volume.shape != tuple(shape):
                    raise ValueError(f"The images of phase {phase + 1:02d} have shape {volume.shape}, the segmentation "
                                     f"{tuple(shape)}.")
                image_state[phase] = volume
            return image_state[phase]

        ctl.log("Following the ED outline points through the cine images (all phases, then back to ED) ...")
        positions, drift = track_cycle(
            ctl, phases, ref_phase, ed_pts, images_of, masks_of, (sx, sy), ft_window, bool(ft_snap), bool(ft_drift), ft_smooth,
            ft_quality, ft_harmonics,
            progress=lambda i, n_total: ctl.progress(int(len(phases) * i / max(n_total, 1)), total))
        ctl.log(f"  points treated as lost during tracking (their step differed from their neighbours' by more than "
                f"{FT_LOST_MM:g} mm, replaced by the neighbours' movement): {drift['lost_pct']:.2f} % of all steps")
        ctl.log(f"  after one full cycle the points were off by median {drift['median_mm']:.2f} mm, "
                f"largest {drift['largest_mm']:.2f} mm"
                + (" (taken out)" if drift["corrected"] else " (NOT taken out)"))
        if drift["median_mm"] > 1.5 and not drift["corrected"]:
            ctl.log("  note: the points did not return to their start; switch on 'take out the drift'")
        tracks = {p: dict(x=ed_pts["x"], y=positions[p] if p != ref_phase else ed_pts["x"].copy(),
                          valid=ed_pts["valid"], weight=ed_pts["weight"]) for p in phases}
        tracks_smooth = smooth_tracks(tracks, phases, time_smoothing)
        tracks_smooth[ref_phase]["y"] = ed_pts["x"].copy()                 # ED stays as it is

        def make_plain(phase):
            return track_displacement(tracks[phase], shape, sx, sy, direction)

        def make_smooth(phase):
            return make_plain(phase) if time_smoothing <= 0 else track_displacement(
                tracks_smooth[phase], shape, sx, sy, direction)

        def make_inverse(phase):
            return track_displacement(tracks_smooth[phase], shape, sx, sy, direction, inverse=True)

        def slices_text(phase):
            return ""
    else:
        motions = {ref_phase: outline_motion(ed_inner, ed_outer, ed_inner, ed_outer, sx, sy, sz)}
        for n, phase in enumerate(phases):
            ctl.check()
            ctl.progress(n, total)
            if phase == ref_phase:
                continue
            outer, inner = masks_of(phase)
            motions[phase] = outline_motion(ed_inner, ed_outer, inner, outer, sx, sy, sz)
        smoothed = smooth_motions(motions, phases, time_smoothing)

        def make_plain(phase):
            return outline_displacement(motions[phase], shape, sx, sy, direction)

        def make_smooth(phase):
            return make_plain(phase) if time_smoothing <= 0 else outline_displacement(
                smoothed[phase], shape, sx, sy, direction)

        def make_inverse(phase):
            return outline_displacement(smoothed[phase], shape, sx, sy, direction, inverse=True)

        def slices_text(phase):
            motion = smoothed[phase]
            n_used, n_all = int(motion["used"].sum()), len(motion["used"])
            return (f"  slices with a cavity outline in both phases: {n_used} of {n_all}"
                    + ("" if n_used == int(np.count_nonzero(ed_inner.any(axis=(1, 2))))
                       else " (the others of the heart are filled in from their neighbours)"))

    steps_text = " and ".join(([] if time_smoothing <= 0 else ["smoothing over time"])
                              + (["wall volume correction"] if keep_wall_volume else []))

    def check_fit(field, phase, phase_masks, before_field=None, extras=None):
        """Log how well the field maps the ED segmentation onto this phase's segmentation; remember
        phases that fit badly. Returns the statistics of this phase (a dict, stored in the file for the
        charts) or None. Never stops the run."""
        try:
            q = registration_quality(field, ed_masks, phase_masks, spacing, direction)
            before = None
            if before_field is not None:
                before = registration_quality(before_field, ed_masks, phase_masks, spacing, direction)
            ctl.log(quality_text(q, before, steps_text))
            if q["max_shift_mm"] > 20.0:
                ctl.log(f"  note: the heart moves by {q['max_shift_mm']:.0f} mm in slice {q.get('shift_slice', 0) + 1}; "
                        f"look at that slice in the 2D Viewer (phase {ref_phase + 1:02d} against {phase + 1:02d}): "
                        "a changing segmentation at the end of the stack looks like movement")
            if not (q["dice_cavity"] >= 0.90 and q["dice_outer"] >= 0.90 and q["folded_pct"] <= 1.0):
                flagged.append(f"phase {phase + 1:02d}: cavity {q['dice_cavity']:.2f}, "
                               f"outer {q['dice_outer']:.2f}, folded {q['folded_pct']:.1f} %")
            voxel = float(np.prod(np.asarray(spacing, dtype=np.float64)))
            inner_ph = np.asarray(phase_masks[1], bool)
            wall_ph = (np.asarray(phase_masks[0], bool) | inner_ph) & ~inner_ph
            stats = dict(
                phase=int(phase), structure=structure, reference_phase=int(ref_phase),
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

    # ---- pass 2: the fields of the phases that need computing ----
    for n, phase in enumerate(todo):
        ctl.check()
        ctl.progress(len(phases) + n, total)
        out_path = out_paths[phase]
        ctl.log(f"Computing the field reference phase {ref_phase + 1:02d} -> phase {phase + 1:02d} (LV), slice by slice")
        phase_masks = masks_of(phase)
        message = slices_text(phase)
        plain_field = make_plain(phase)                  # no smoothing, no correction
        field = make_smooth(phase)
        extras = {}
        if keep_wall_volume:
            try:
                field, info = enforce_wall_volume(field, ed_masks, phase_masks, spacing, direction, max_overlap_loss)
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
        stats = check_fit(field, phase, phase_masks, plain_field if steps_text else None, extras)
        if stats:
            all_stats.append(stats)
        magnitude = np.linalg.norm(field, axis=-1).astype(np.float32)
        arrays = dict(displacement=field, magnitude=magnitude,
                      spacing=np.asarray(spacing, dtype=np.float64),
                      direction=np.asarray(direction, dtype=np.float64),
                      origin=np.asarray(origin, dtype=np.float64))
        message += f"; forward max={float(np.nanmax(magnitude)):.2f} mm"
        if compute_inverse:
            ctl.check()
            # x_phase -> x_ED on the phase grid (the viewer negates it to show ED->phase)
            inverse_field = make_inverse(phase)
            if keep_wall_volume:
                try:
                    inverse_field = enforce_wall_volume(inverse_field, phase_masks, ed_masks, spacing, direction,
                                                        max_overlap_loss)[0]
                except Exception as error:  # noqa: BLE001
                    ctl.log(f"  inverse wall volume correction skipped ({error})")
            inverse_magnitude = np.linalg.norm(inverse_field, axis=-1).astype(np.float32)
            arrays.update(inverse_displacement=inverse_field, inverse_magnitude=inverse_magnitude,
                          inverse_spacing=np.asarray(spacing, dtype=np.float64),
                          inverse_direction=np.asarray(direction, dtype=np.float64),
                          inverse_origin=np.asarray(origin, dtype=np.float64))
            message += f", inverse max={float(np.nanmax(inverse_magnitude)):.2f} mm"
        np.savez_compressed(out_path, **arrays, **meta, **({"stats_json": np.asarray(json.dumps(stats))} if stats else {}))
        ctl.log(f"  saved {out_path.name};{message}")

    ctl.progress(total, total)
    if all_stats:
        changes = np.asarray([s["wall_volume_change_pct"] for s in all_stats])
        ctl.log(f"\nWall volume change of the final field: median {np.median(changes):+.1f} %, "
                f"largest {changes[np.argmax(np.abs(changes))]:+.1f} % (over {len(changes)} phases).")
    if flagged:
        ctl.log("\nPhases whose field fits the segmentation badly (overlap < 0.90 or folded > 1 %):")
        for line in flagged:
            ctl.log("  " + line)
    ctl.log("\nDisplacement finished. Inspect the fields before interpreting them physiologically.")
    ctl.log("Statistics charts (overlap, folding, wall volume, shifts, histograms): use 'Show displacement "
            "statistics' on this tab.")
    return {"reference": ref_phase, "references": {structure: ref_phase}}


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
                "volume_scale", "volume_limited_by")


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
                values = [row.get(key, "") if row.get(key) is not None else "" for key in SCALAR_STATS]
                for name in ("phase", "reference_phase"):            # phases are counted from 1, like everywhere else
                    if values[SCALAR_STATS.index(name)] != "":
                        values[SCALAR_STATS.index(name)] = int(values[SCALAR_STATS.index(name)]) + 1
                writer.writerow(values)


# the short description shown when the mouse rests over a chart: (row, column) -> text
PANEL_HELP = {
    (0, 0): "Overlap with the segmentation, per phase.\nDice score between the ED outline moved by the field and your "
            "real mask of that phase (1 = identical). Low values mean the field does not follow your contours there.",
    (0, 1): "The same overlap values as a histogram: how many phases fall in each overlap range.\n"
            "A narrow bar group near 1 is good; a tail to the left shows a few badly matched phases.",
    (0, 2): "Wall volume change of the field, per phase (median over the wall).\n"
            "Muscle is nearly incompressible, so this should stay close to 0 %.",
    (0, 3): "The wall volume change values as a histogram over the phases.\n"
            "The bars should sit around 0 %.",
    (1, 0): "Largest single shift of any point inside the heart, per phase, in mm.\n"
            "Smooth curves are expected. Sharp spikes can point to a badly matched region in that phase.",
    (1, 1): "The largest-shift values as a histogram: how many phases have a largest shift of a given size.\n"
            "Isolated bars far to the right are the spikes seen in the line chart.",
    (1, 2): "Volume change of single wall points, all phases pooled.\n"
            "Determinant 1 = no change, 0.5 = squeezed to half, 2 = doubled. A narrow peak at 1 means the "
            "field is locally volume-preserving.",
    (1, 3): "The same wall point volume changes, but only for end-systole (the phase with the smallest cavity).\n"
            "This is the moment that matters most for radial strain; the spread is usually widest here.",
    (2, 0): "Folding of the field, per phase: share of the heart volume where the field folds onto itself.\n"
            "Folded regions are physically impossible, so this should stay at 0 %.",
    (2, 1): "How much of the wall volume correction could be used, per phase.\n"
            "100 % = the full correction was applied. Less means the folding check or the overlap limit "
            "held it back in that phase.",
    (2, 2): "Volume of your segmentation masks by phase, in % of the reference phase.\n"
            "Dark: wall, light: cavity. If the wall changes a lot here, a constant wall volume in the field "
            "cannot match your masks everywhere.",
}


def statistics_figure(stats_by_structure, title="Displacement statistics"):
    """Line charts per phase and histograms of the statistics of the displacement run, as a matplotlib
    Figure (11 panels). stats_by_structure: {'lv': [row, ...], 'rv': [...]} from load_statistics.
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
    lines(axes[0, 2], "Wall volume change of the field",
          [("wall_volume_change_pct", "dark", "wall volume change")],
          "Median volume change of the wall (%)", zero=0.0)
    lines(axes[2, 0], "Folding of the field", [("folded_pct", "dark", "folded")], "Heart volume that is folded (%)", zero=0.0)
    # row 2
    lines(axes[1, 0], "Largest displacement inside the heart", [("max_shift_mm", "dark", "largest shift")], "mm")
    scale_rows = {}
    for structure, rows in stats_by_structure.items():
        scale_rows[structure] = [dict(r, volume_pct=None if r.get("volume_scale") is None else 100 * r["volume_scale"])
                                 for r in rows]
    saved = dict(stats_by_structure)
    lines(axes[2, 1], "Share of the wall volume correction that could be used",
          [("volume_pct", "dark", "wall volume correction")], "Share used (%)", data=scale_rows)
    # the bottom row has three charts: standard size, centred (the fourth slot stays empty)
    half_column = 0.5 * (axes[2, 1].get_position().x0 - axes[2, 0].get_position().x0)
    axes[2, 3].remove()
    for ax in axes[2, :3]:
        box = ax.get_position()
        ax.set_position([box.x0 + half_column, box.y0, box.width, box.height])
    # row 3: volumes of the segmentation and histograms over the phases
    rel_rows = {}
    for structure, rows in saved.items():
        ref = next((r for r in rows if r["phase"] == r["reference_phase"]), None)
        wall0 = max((r["wall_mask_mm3"] for r in rows), default=1.0) if ref is None else ref["wall_mask_mm3"]
        cav0 = max((r["cavity_mask_mm3"] for r in rows), default=1.0) if ref is None else ref["cavity_mask_mm3"]
        rel_rows[structure] = [dict(r, wall_rel=100.0 * r["wall_mask_mm3"] / max(wall0, 1e-9),
                                    cavity_rel=100.0 * r["cavity_mask_mm3"] / max(cav0, 1e-9)) for r in rows]
    lines(axes[2, 2], "Volume of the segmentation\ndark: wall, light: cavity (reference phase = 100 %)",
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
    phase_hist(axes[0, 3], "Spread of the wall volume change over the phases",
               [("wall_volume_change_pct", "wall volume change", None)],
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
            after = pick(rows)
            if after is not None and after.sum() > 0:
                ax.bar(centres, 100.0 * after / after.sum(), width=edges[1] - edges[0], color=shade(structure, False),
                       label=(f"{names.get(structure, structure)} " if many else "") + "wall points")
        ax.axvline(1.0, color="#bbbbbb", lw=0.8)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, frameon=False)

    def pooled(rows):
        return np.sum([r["wall_det_hist"] for r in rows if r.get("wall_det_hist")], axis=0) if rows else None

    def end_systole(rows):
        row = min(rows, key=lambda r: r["cavity_mask_mm3"]) if rows else None
        if row is None:
            return None
        return np.asarray(row["wall_det_hist"]) if row.get("wall_det_hist") else None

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


class DisplacementTab(TaskTab):
    ORANGE_SETTINGS = True  # orange Settings box, like Re-Organise and Segment

    def __init__(self, ctx):
        super().__init__(
            ctx, "Compute the CMRI Displacement Data",
            # rich text; div blocks (unlike p) add no spacing around the bullet list
            "<div>Computes displacement measures for the left ventricle from the cavity and outer outlines "
            "of the segmentation (polar mapping from the outlines, or feature tracking through the cine images):</div>"
            "<ul style=\"margin-top: 0px; margin-bottom: 0px;\">"
            "<li>A forward projection of the end-diastolic (ED) phase to the current phase field "
            "on the ED grid, and</li>"
            "<li>An inverse projection of the current phase to the ED phase on the current "
            "phase grid</li>"
            "</ul>"
            f"<div>all in patient mm coordinates. A {_red('lv_displacement.npz')} is saved in every phase folder. "
            "The right ventricle is not computed (yet).</div>")
        self.result_combo = RichComboBox()
        for key in RESULT_KEYS:
            self.result_combo.addItem(slot_name(ctx, key), key)  # the names from the Setup tab
        self.result_combo.addItem("", "AB")  # "<name A> and <name B>", text set below
        self.form.addRow("Compute displacement for patient(s)", self.result_combo)
        self.result_combo.currentIndexChanged.connect(self.update_stats_button)
        ctx.grid_changed.connect(self.update_slot_options)  # new segmentations / edited names
        ctx.fields_changed.connect(self.update_slot_options)
        self.auto_check = QCheckBox("Detect ED automatically (largest cavity volume)")
        self.auto_check.setChecked(True)
        self.form.addRow(self.auto_check)
        self.ref_spin = QSpinBox()
        self.ref_spin.setRange(1, 1000)       # phases are counted from 1, like in the viewers
        self.ref_spin.setEnabled(False)
        self.auto_check.toggled.connect(lambda on: self.ref_spin.setEnabled(not on))
        self.form.addRow("Reference phase (if not automatic)", self.ref_spin)
        self.method_combo = QComboBox()
        self.method_combo.addItem("Polar mapping", METHOD_POLAR)
        self.method_combo.addItem("Feature tracking", METHOD_FEATURE)
        method_tip = ("Polar mapping: uses only the outlines of your segmentation. Every point keeps its direction "
                      "from the cavity centre and is moved along that line so the outlines of the two phases "
                      "match. Fast, needs no images, fits your outlines exactly, but cannot see sliding along "
                      "the wall.\n"
                      "Feature tracking: follows the ED outline points through the cine images (small patches of "
                      "grey values, phase to phase, back to the ED image). Sees movement along the wall, but cine "
                      "images have almost no pattern inside the muscle, so it mostly follows the edges; radial "
                      "strain stays the weak value. Needs the DICOM files where Segment found them.")
        self.method_combo.setToolTip(method_tip)
        self.form.addRow("Displacement method", self.method_combo)
        self.form.labelForField(self.method_combo).setToolTip(method_tip)
        self.ft_snap_check = QCheckBox("Feature tracking: keep the tracked points on your segmentation outlines")
        self.ft_snap_check.setChecked(True)
        self.ft_snap_check.setToolTip("After every step the tracked points are put back onto the outline of that "
                                      "phase: only the position ALONG the outline comes from the images. Recommended: "
                                      "the images alone drift away from the outlines.")
        self.form.addRow(self.ft_snap_check)
        self.ft_drift_check = QCheckBox("Feature tracking: take out the drift after one full cycle")
        self.ft_drift_check.setChecked(True)
        self.ft_drift_check.setToolTip("The points are followed through all phases and back to the ED image. They "
                                       "should end where they started; the difference is taken out, spread evenly "
                                       "over the cycle.")
        self.form.addRow(self.ft_drift_check)
        self.ft_window_spin = QSpinBox()
        self.ft_window_spin.setRange(5, 25)
        self.ft_window_spin.setSingleStep(2)
        self.ft_window_spin.setValue(9)
        window_tip = ("Feature tracking: size of the image patch around each point, in pixels (odd). Small patches "
                      "follow detail but get lost on flat areas; large patches are steadier but blur the movement.")
        self.ft_window_spin.setToolTip(window_tip)
        self.form.addRow("Feature tracking: patch size (pixels)", self.ft_window_spin)
        self.form.labelForField(self.ft_window_spin).setToolTip(window_tip)
        self.ft_quality_combo = QComboBox()
        for key_, label_ in QUALITY_NAMES.items():
            self.ft_quality_combo.addItem(label_, key_)
        self.ft_quality_combo.setCurrentIndex(1)                   # smooth motion model
        quality_tip = ("Standard: the points are followed from phase to phase, smoothed along the wall.\n"
                       "Smooth motion model: the movement along the wall is replaced by a smooth model: a few harmonics "
                       "around the heart, smoothed between slices and over the cardiac cycle. Much smoother "
                       "circumferential strain, but local differences smaller than the model can show are flattened.\n"
                       "Plus direct matching: in addition every phase is matched directly with the ED image, so errors "
                       "cannot add up over many steps (a match is only used where matching back agrees). Experimental: "
                       "in synthetic tests it gave no gain, because the muscle looks different in each phase.")
        self.ft_quality_combo.setToolTip(quality_tip)
        self.form.addRow("Feature tracking: quality", self.ft_quality_combo)
        self.form.labelForField(self.ft_quality_combo).setToolTip(quality_tip)
        self.ft_harmonics_spin = QSpinBox()
        self.ft_harmonics_spin.setRange(1, 8)
        self.ft_harmonics_spin.setValue(3)
        harmonics_tip = ("Motion model only: how detailed the circumferential movement model is. The basic part is the "
                         "twist of the whole ring; 1 harmonic adds one wave around the heart; 3 allows up to three waves (about 120 degree "
                         "wide features). Fewer = smoother and steadier, more = follows local differences but "
                         "also more noise.")
        self.ft_harmonics_spin.setToolTip(harmonics_tip)
        self.form.addRow("Feature tracking: motion model harmonics", self.ft_harmonics_spin)
        self.form.labelForField(self.ft_harmonics_spin).setToolTip(harmonics_tip)
        self.ft_quality_combo.currentIndexChanged.connect(lambda *_: self._sync_method())
        self.ft_smooth_spin = QDoubleSpinBox()
        self.ft_smooth_spin.setRange(0.0, 90.0)
        self.ft_smooth_spin.setSingleStep(5.0)
        self.ft_smooth_spin.setDecimals(0)
        self.ft_smooth_spin.setSuffix(" deg")
        self.ft_smooth_spin.setValue(FT_SMOOTH_DEGREES)
        smooth_tip = ("Feature tracking: smoothing of the movement ALONG the wall (circumferential), in degrees around "
                      "the heart. Images only tell the tracker how far a point moved across an edge, so the movement "
                      "along the wall is noisy, and circumferential strain (its derivative) becomes patchy. Larger "
                      "values give a smoother strain map but flatten real local differences. The same setting also "
                      "smooths this movement between neighbouring slices. 0 = only the basic smoothing, no smoothing "
                      "between slices. The movement across the wall (radial) is not affected.")
        self.ft_smooth_spin.setToolTip(smooth_tip)
        self.form.addRow("Feature tracking: smoothing along the wall", self.ft_smooth_spin)
        self.form.labelForField(self.ft_smooth_spin).setToolTip(smooth_tip)
        self.method_combo.currentIndexChanged.connect(lambda *_: self._sync_method())
        self._sync_method()
        self.time_spin = QDoubleSpinBox()
        self.time_spin.setRange(0.0, TIME_SMOOTHING_MAX)
        self.time_spin.setSingleStep(0.25)
        self.time_spin.setDecimals(2)
        self.time_spin.setValue(1.0)
        time_tip = ("Smooths the movement of every slice over the cardiac cycle (the cycle is treated as a loop). "
                    "First single-phase jumps are removed (median of three neighbouring phases), then the outlines "
                    "are smoothed with a Gaussian of this width, in phases.\n"
                    "0 = off. 1 = mild (default): removes jitter and one-phase glitches. In a smooth test cycle the "
                    "end-systolic peak was lowered by about 0.4 % with 49 phases, 1.5 % with 30 phases and 3 % with "
                    "20 phases. Larger values flatten the peaks more, so the peak strain gets smaller.")
        self.time_spin.setToolTip(time_tip)
        self.form.addRow("Smooth the motion over time (phases; 0 = off)", self.time_spin)
        self.form.labelForField(self.time_spin).setToolTip(time_tip)
        self.volume_check = QCheckBox("Keep the wall volume constant (incompressible muscle; recommended)")
        self.volume_check.setChecked(True)
        self.volume_check.setToolTip(
            "Heart muscle hardly changes its volume. The plain mapping can stretch the wall unevenly between "
            "the two outlines, so the wall volume of the field drifts from phase to phase. After the mapping the "
            "field is corrected so that the volume of the wall stays the same: where the wall shortens around "
            "the ring it thickens. The cavity is not constrained. The log shows the wall volume change before "
            "and after, and the overlap with your segmentation before and after.")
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
                                     "computed for the selected patient(s).")
        self.stats_button.clicked.connect(self.show_statistics)
        self._stat_dialogs = []
        self._place_stats_button()
        self.update_stats_button()
        self.skip_check = QCheckBox("Skip phases already computed with identical settings")
        self.skip_check.setChecked(True)
        self.form.addRow(self.skip_check)
        self.update_slot_options()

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
        """Grey the statistics button out until the selected patient(s) have statistics."""
        button = getattr(self, "stats_button", None)
        if button is None:
            return
        found = False
        for key in list(self.result_combo.currentData() or "A"):
            folder = self.ctx.result_dir(key)
            if not str(folder).strip() or not Path(str(folder)).is_dir():
                continue
            if has_statistics(folder, STRUCTURE_LV):
                found = True
                break
        button.setEnabled(found)

    def _sync_method(self):
        """The feature tracking options only matter for feature tracking."""
        feature = self.method_combo.currentData() == METHOD_FEATURE
        for widget in (self.ft_snap_check, self.ft_drift_check, self.ft_window_spin, self.ft_smooth_spin,
                       self.ft_quality_combo):
            widget.setEnabled(feature)
        self.ft_harmonics_spin.setEnabled(feature and self.ft_quality_combo.currentData() != QUALITY_STANDARD)

    def _sync_overlap_limit(self):
        """The overlap limit belongs to the wall volume correction."""
        spin = getattr(self, "overlap_spin", None)
        volume = getattr(self, "volume_check", None)
        if spin is None or volume is None:
            return
        on = volume.isChecked()
        spin.setEnabled(on)
        label = self.form.labelForField(spin)
        if label is not None:
            label.setEnabled(on)

    def show_statistics(self, *_):
        """Open the statistics charts of the selected patient(s)."""
        for key in list(self.result_combo.currentData() or "A"):
            folder = self.ctx.result_dir(key)
            stats = {}
            if str(folder).strip() and Path(str(folder)).is_dir():
                rows = load_statistics(folder, STRUCTURE_LV)
                if rows:
                    stats[STRUCTURE_LV] = rows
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

    def _has(self, key):
        """True when the patient's Results folder holds a left-ventricle segmentation."""
        folder = self.ctx.result_dir(key)
        if not str(folder).strip() or not Path(str(folder)).is_dir():
            return False
        return bool(list_lv_phases(folder))

    def update_slot_options(self, *_):
        """Show the Setup-tab names, and grey out every patient without a segmentation."""
        usable = {key: self._has(key) for key in RESULT_KEYS}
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
        self.update_stats_button()

    def make_job(self):
        keys = list(self.result_combo.currentData())  # "A", "B" or "AB"
        folders = []
        for key in keys:
            folder = self.ctx.result_dir(key)
            if not self._has(key):
                raise ValueError(
                    f"No left-ventricle phases found for {slot_name(self.ctx, key)} in:\n{folder}\n\n"
                    "Run Segment (LV) first, or check the folders on the Setup tab.")
            folders.append((key, folder))
        settings = (None if self.auto_check.isChecked() else self.ref_spin.value() - 1,
                    True, self.skip_check.isChecked(),     # inverse fields: always computed
                    self.volume_check.isChecked(),
                    (None if self.overlap_spin.value() >= 1.0 else float(self.overlap_spin.value())),
                    float(self.time_spin.value()),
                    str(self.method_combo.currentData()), self.ft_snap_check.isChecked(),
                    self.ft_drift_check.isChecked(), int(self.ft_window_spin.value()),
                    float(self.ft_smooth_spin.value()),
                    str(self.ft_quality_combo.currentData()), int(self.ft_harmonics_spin.value()))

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
