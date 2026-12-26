"""
Fat Cat's Heart - 3D viewer
===================================
Signed-distance-field mesh of the LV wall or cavity, or the RV wall or cavity, coloured by
displacement or Green-Lagrange strain, with phase playback, VTP mesh export and MP4 export.
Reads lv_3d_grid.npz (Segment) and lv_displacement.npz (Displacement).

Needs pyvista, pyvistaqt and scikit-image (the rest of the app still works without them).

GUI: ViewerTab (loaded by Main)
"""

from html import escape
import csv
import json
import numpy as np
import traceback

from collections import OrderedDict
from pathlib import Path

from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
)

from scipy.spatial import cKDTree

from PyQt5.QtCore import QEvent, QPoint, QPointF, QRectF, QTimer, QUrl, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QDesktopServices, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QSplitter,
    QToolTip,
    QApplication,
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

# shared code: Main registers itself under this name when run as a script
from Reorganise import RICH_ROLE, RichComboBox, name_html  # drop-down that can colour a word
from Main import (
    APP_NAME,
    Cancelled,
    DISPLACEMENT_FILENAME,
    PHASE_MATCH_MODES,
    RV_DISPLACEMENT_FILENAME,
    PhaseMatcher,
    RESULT_KEYS,
    calculate_voxel_spacing,
    cavity_volumes,
    cycle_positions,
    detect_ed_phase,
    list_lv_phases,
    list_phases,
    load_phase,
    phase_times,
    same_patient,
    shared_phases,
    slot_name,
    stored_reference_phase,
)


# ============================================================
# OPTIONAL 3D DEPENDENCIES AND DEFAULTS
# ============================================================


try:
    import pyvista as pv
    from pyvistaqt import QtInteractor
    from skimage.measure import marching_cubes

    VIEWER_IMPORT_ERROR = None
except Exception as _exc:  # noqa: BLE001
    pv = QtInteractor = marching_cubes = None
    VIEWER_IMPORT_ERROR = _exc


DISPLACEMENT_CLIM_MM = (0.0, 15.0)  # fixed across phases for comparison


DISTANCE_CLIM_MM = (0.0, 5.0)  # colour range for the distance between two results


DISTANCE_KEY = "Distance between results (mm)"


DISTANCE_SCALAR = "Distance_to_other_result_mm"


# display modes: label and the results drawn
MODE_SIDE_BY_SIDE, MODE_OVERLAID = 2, 3
RESULT_MODES = (
    ("Result A", ("A",)),
    ("Result B", ("B",)),
    ("A and B side by side", ("A", "B")),
    ("A and B overlaid", ("A", "B")),
)


# the four surfaces that can be switched on and off, and the colour of each
PART_COLOUR_NAMES = {"LV Wall": "red (A) / cyan (B)", "LV Cavity": "green (A) / purple (B)",
                     "RV Wall": "blue (A) / yellow (B)", "RV Cavity": "orange (A) / pink (B)"}
SURFACE_PARTS = ("LV Wall", "LV Cavity", "RV Wall", "RV Cavity")
# eight fixed colours: each patient keeps its own colour for every surface, in every view
# (overlaid: patient A is the see-through surface, patient B the wire frame, same colours)
PART_COLOURS = {("LV Wall", "A"): "#e02020", ("LV Cavity", "A"): "#2ca02c",       # red, green
                ("RV Wall", "A"): "#1f5fd6", ("RV Cavity", "A"): "#ff8c1a",       # blue, orange
                ("LV Wall", "B"): "#00c8e0", ("LV Cavity", "B"): "#8e44ad",       # cyan, purple
                ("RV Wall", "B"): "#f2d600", ("RV Cavity", "B"): "#ff5fa8"}       # yellow, pink
PART_ACTOR = {"LV Wall": "lv_surface", "LV Cavity": "lv_cavity",
              "RV Wall": "rv_wall", "RV Cavity": "rv_cavity"}


SIDE_BY_SIDE_GAP_MM = 10.0  # empty space between the two hearts in the side-by-side view


DEFAULT_PHASE = 25


DEFAULT_SDF_SMOOTHING_MM = 0.8


DEFAULT_MESH_ITERATIONS = 10


DEFAULT_RELAXATION = 0.01


# ============================================================
# MESH, SIGNED DISTANCE FIELD, DISPLACEMENT SAMPLING AND STRAIN (unchanged from your visualizer)
# ============================================================


def sample_displacement_on_mesh(mesh, displacement_data):
    """
    Interpolate the physical displacement vector field onto mesh vertices.

    The field is defined on the reference image grid. Mesh points must be
    expressed in the same DICOM patient coordinate system and units (mm).
    """
    field = displacement_data["field"]
    spacing = displacement_data["spacing"]
    direction = displacement_data["direction"]
    origin = displacement_data["origin"]

    # Physical point = origin + direction @ diag(spacing) @ [i,j,k].
    index_to_physical = direction @ np.diag(spacing)
    physical_to_index = np.linalg.inv(index_to_physical)

    ijk = (mesh.points - origin) @ physical_to_index.T
    coords_zyx = np.vstack((ijk[:, 2], ijk[:, 1], ijk[:, 0]))

    components = []
    for component in range(3):
        values = map_coordinates(
            field[..., component],
            coords_zyx,
            order=1,
            mode="nearest",
        )
        components.append(values.astype(np.float32))

    vectors = np.column_stack(components)
    magnitude = np.linalg.norm(vectors, axis=1).astype(np.float32)

    return vectors, magnitude


def calculate_strain_tensor(displacement_data, displacement_sign=1.0,
                            smoothing_sigma=0.75):
    """Return the Green-Lagrange strain tensor on the ED reference grid.

    Displacement vectors are physical patient-coordinate millimetres. The
    displacement gradient is differentiated in physical coordinates, not
    voxel-index coordinates. The resulting tensor is dimensionless.
    """
    field = np.asarray(displacement_data["field"], dtype=np.float32)
    spacing = np.asarray(displacement_data["spacing"], dtype=np.float64)
    direction = np.asarray(displacement_data["direction"], dtype=np.float64).reshape(3, 3)
    if field.ndim != 4 or field.shape[-1] != 3:
        raise ValueError(f"Expected displacement shape (z,y,x,3), got {field.shape}")
    if min(field.shape[:3]) < 2:
        raise ValueError("Strain calculation requires at least two voxels along each image axis.")

    u = np.empty_like(field, dtype=np.float32)
    for component in range(3):
        u[..., component] = gaussian_filter(
            field[..., component] * float(displacement_sign),
            sigma=float(smoothing_sigma), mode="nearest"
        )

    # Derivatives with respect to image index [i,j,k] = [x,y,z].
    grad_index = np.empty((*field.shape[:3], 3, 3), dtype=np.float32)
    for component in range(3):
        du_dk, du_dj, du_di = np.gradient(u[..., component], edge_order=1)
        grad_index[..., component, 0] = du_di
        grad_index[..., component, 1] = du_dj
        grad_index[..., component, 2] = du_dk

    # Physical point = origin + (direction @ diag(spacing)) @ [i,j,k].
    index_to_physical = direction @ np.diag(spacing)
    grad_physical = np.einsum(
        "...ab,bc->...ac", grad_index, np.linalg.inv(index_to_physical)
    )
    identity = np.eye(3, dtype=np.float32)
    deformation_gradient = grad_physical + identity
    right_cauchy_green = np.einsum(
        "...ji,...jk->...ik", deformation_gradient, deformation_gradient
    )
    strain_tensor = 0.5 * (right_cauchy_green - identity)
    principal = np.linalg.eigvalsh(strain_tensor).astype(np.float32)
    jacobian = np.linalg.det(deformation_gradient).astype(np.float32)
    return strain_tensor, principal, jacobian


def _lv_centerline_from_cavity(phase_data):
    """Estimate a smooth physical LV cavity centerline through SAX slices."""
    cavity = np.asarray(phase_data["inner"], dtype=bool)
    grids = [np.asarray(phase_data[k], dtype=np.float64) for k in ("x", "y", "z")]
    nz = cavity.shape[0]
    centers = np.full((nz, 3), np.nan, dtype=np.float64)

    for k in range(nz):
        yy, xx = np.nonzero(cavity[k])
        if len(xx) == 0:
            continue
        centers[k] = [
            np.mean(grids[c][k, yy, xx]) for c in range(3)
        ]

    valid = np.flatnonzero(np.all(np.isfinite(centers), axis=1))
    if len(valid) < 2:
        raise ValueError(
            "Cannot define LV anatomical axes: fewer than two SAX slices contain cavity voxels."
        )

    slice_index = np.arange(nz, dtype=np.float64)
    for c in range(3):
        centers[:, c] = np.interp(slice_index, valid, centers[valid, c])
        centers[:, c] = gaussian_filter1d(centers[:, c], sigma=1.0, mode="nearest")

    tangent = np.gradient(centers, axis=0)
    norm = np.linalg.norm(tangent, axis=1)
    # Fall back to the mean slice-stack direction if a local derivative vanishes.
    fallback = np.mean(tangent[norm > 1e-8], axis=0) if np.any(norm > 1e-8) else np.array([0., 0., 1.])
    fallback /= max(np.linalg.norm(fallback), 1e-12)
    for k in range(nz):
        if norm[k] <= 1e-8:
            tangent[k] = fallback
        else:
            tangent[k] /= norm[k]
    return centers, tangent


STRAIN_BAND_VOXELS = 10      # margin around the ED LV masks: the smoothing, the gradient and the interpolation reach 5


def strain_box(ed_phase_data, margin=STRAIN_BAND_VOXELS):
    """Slices (z, y, x) that hold the ED left ventricle plus a safety margin, or None for the whole volume."""
    mask = np.asarray(ed_phase_data["inner"], bool) | np.asarray(ed_phase_data["outer"], bool)
    if not mask.any():
        return None
    box = []
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        where = np.flatnonzero(mask.any(axis=other))
        box.append(slice(max(int(where[0]) - margin, 0), min(int(where[-1]) + margin + 1, mask.shape[axis])))
    box = tuple(box)
    if all(b.start == 0 and b.stop == n for b, n in zip(box, mask.shape)):
        return None
    return box


def calculate_anatomical_strain_fields(displacement_data, ed_phase_data,
                                       displacement_sign=1.0,
                                       smoothing_sigma=0.75, crop=True):
    """Calculate LV radial, circumferential and longitudinal Green-Lagrange strain.

    The ED cavity centerline defines the local long axis. Radial points from
    the cavity centerline toward the myocardium, after removing its longitudinal
    component. Circumferential is the orthogonal in-plane direction. The
    tensor is projected into this local orthonormal basis at every ED voxel.
    """
    full_shape = np.asarray(displacement_data["field"]).shape[:3]
    box = strain_box(ed_phase_data) if crop else None
    if box is not None and tuple(np.asarray(ed_phase_data["x"]).shape) != tuple(full_shape):
        box = None                      # grids differ: let the check below report it
    if box is not None:                 # only the band around the left ventricle is differentiated
        displacement_data = dict(displacement_data)
        displacement_data["field"] = np.asarray(displacement_data["field"])[box]
    tensor, principal, jacobian = calculate_strain_tensor(
        displacement_data, displacement_sign, smoothing_sigma
    )
    centers, long_axis = _lv_centerline_from_cavity(ed_phase_data)
    x = np.asarray(ed_phase_data["x"], dtype=np.float32)
    y = np.asarray(ed_phase_data["y"], dtype=np.float32)
    z = np.asarray(ed_phase_data["z"], dtype=np.float32)
    if box is not None:
        x, y, z = x[box], y[box], z[box]
        centers, long_axis = centers[box[0]], long_axis[box[0]]
    shape = x.shape
    if tensor.shape[:3] != shape:
        raise ValueError(
            "ED segmentation grid and forward displacement grid differ in shape; "
            "resample them to the same reference grid before strain calculation."
        )

    fields = {
        "Strain_MaxPrincipal_pct": principal[..., 2] * 100.0,
        "Strain_MinPrincipal_pct": principal[..., 0] * 100.0,
        "Strain_PatientX_pct": tensor[..., 0, 0] * 100.0,
        "Strain_PatientY_pct": tensor[..., 1, 1] * 100.0,
        "Strain_PatientZ_pct": tensor[..., 2, 2] * 100.0,
        "Strain_Volumetric_pct": (jacobian - 1.0) * 100.0,
    }

    radial = np.empty((*shape, 3), dtype=np.float32)
    circumferential = np.empty_like(radial)
    longitudinal = np.empty_like(radial)
    for k in range(shape[0]):
        l = long_axis[k]
        longitudinal[k] = l.astype(np.float32)
        points = np.stack((x[k], y[k], z[k]), axis=-1)
        r = points - centers[k]
        r -= np.sum(r * l, axis=-1, keepdims=True) * l
        r_norm = np.linalg.norm(r, axis=-1, keepdims=True)
        # Avoid undefined radial directions in background/far outside LV.
        r = np.divide(r, np.maximum(r_norm, 1e-8), out=np.zeros_like(r), where=r_norm > 1e-8)
        c = np.cross(l[None, None, :], r)
        c_norm = np.linalg.norm(c, axis=-1, keepdims=True)
        c = np.divide(c, np.maximum(c_norm, 1e-8), out=np.zeros_like(c), where=c_norm > 1e-8)
        radial[k] = r
        circumferential[k] = c

    # e_a = a.T E a; einsum avoids constructing three full matrix products.
    fields["Strain_Radial_pct"] = np.einsum(
        "...i,...ij,...j->...", radial, tensor, radial
    ).astype(np.float32) * 100.0
    fields["Strain_Circumferential_pct"] = np.einsum(
        "...i,...ij,...j->...", circumferential, tensor, circumferential
    ).astype(np.float32) * 100.0
    fields["Strain_Longitudinal_pct"] = np.einsum(
        "...i,...ij,...j->...", longitudinal, tensor, longitudinal
    ).astype(np.float32) * 100.0
    if box is not None:                 # back onto the full grid; outside the band stays empty (NaN)
        for name, band in list(fields.items()):
            whole = np.full(full_shape, np.nan, dtype=np.float32)
            whole[box] = band
            fields[name] = whole
    return fields


def sample_scalar_field_at_points(points, scalar_field, displacement_data):
    """Interpolate a scalar image-grid field at physical patient-coordinate points."""
    spacing = np.asarray(displacement_data["spacing"], dtype=np.float64)
    direction = np.asarray(displacement_data["direction"], dtype=np.float64).reshape(3, 3)
    origin = np.asarray(displacement_data["origin"], dtype=np.float64)
    index_to_physical = direction @ np.diag(spacing)
    ijk = (np.asarray(points) - origin) @ np.linalg.inv(index_to_physical).T
    coords_zyx = np.vstack((ijk[:, 2], ijk[:, 1], ijk[:, 0]))
    return map_coordinates(
        np.asarray(scalar_field, dtype=np.float32), coords_zyx,
        order=1, mode="nearest"
    ).astype(np.float32)


def calculate_sdf(mask, spacing, smoothing_mm):

    """
    Convert binary segmentation to a signed
    distance field.

    Negative values = inside segmentation.
    Positive values = outside segmentation.
    Zero = segmentation boundary.
    """

    mask = np.asarray(mask, dtype=bool)

    if not np.any(mask):

        raise ValueError(
            "Segmentation mask is empty."
        )

    if np.all(mask):

        raise ValueError(
            "Segmentation mask is completely filled."
        )

    # Pad to ensure the exterior is represented
    padded_mask = np.pad(
        mask,
        pad_width=1,
        mode="constant",
        constant_values=False
    )

    # Distance inside
    distance_inside = distance_transform_edt(
        padded_mask,
        sampling=spacing
    )

    # Distance outside
    distance_outside = distance_transform_edt(
        ~padded_mask,
        sampling=spacing
    )

    # Signed distance
    sdf = (
        distance_outside
        - distance_inside
    )

    # Remove padding
    sdf = sdf[1:-1, 1:-1, 1:-1]

    # Convert smoothing from mm to voxel units
    sigma_voxels = tuple(
        smoothing_mm / s
        for s in spacing
    )

    # Smooth continuous distance field
    if smoothing_mm > 0:

        sdf = gaussian_filter(
            sdf,
            sigma=sigma_voxels,
            mode="nearest"
        )

    return sdf


def map_vertices_to_patient_coordinates(
    vertices_ijk,
    x,
    y,
    z
):

    """
    Convert fractional voxel indices into
    original DICOM patient coordinates.

    vertices_ijk order:
        slice, row, column
    """

    vertices_xyz = np.column_stack([

        map_coordinates(
            coordinate_grid,
            vertices_ijk.T,
            order=1,
            mode="nearest"
        )

        for coordinate_grid in (x, y, z)

    ])

    return vertices_xyz


def pad_for_closed_ends(mask, x, y, z):
    """Add one empty voxel layer on every side so marching cubes can cap the open ends.

    The coordinate grids are extended linearly (the new layer continues the slice spacing), so the
    cap lies half a voxel beyond the outermost slice centre."""
    def extend(grid):
        grid = np.asarray(grid)
        for axis in range(grid.ndim):
            widths = [(0, 0)] * grid.ndim
            widths[axis] = (1, 1)
            if grid.shape[axis] >= 2:
                grid = np.pad(grid, widths, mode="reflect", reflect_type="odd")  # linear extrapolation
            else:
                grid = np.pad(grid, widths, mode="edge")
        return grid

    return np.pad(np.asarray(mask, dtype=bool), 1, mode="constant", constant_values=False), \
        extend(x), extend(y), extend(z)


def reconstruct_sdf_mesh(
    mask,
    x,
    y,
    z,
    smoothing_mm,
    mesh_iterations,
    relaxation,
    close_ends=False
):

    spacing = calculate_voxel_spacing(
        x, y, z
    )

    # Without this, a mask that reaches the first/last slice (or the image edge) leaves the
    # surface open there, because marching cubes needs background on both sides of the surface.
    if close_ends:
        mask, x, y, z = pad_for_closed_ends(mask, x, y, z)

    # Generate signed distance field
    sdf = calculate_sdf(
        mask,
        spacing,
        smoothing_mm
    )

    # Extract zero-level surface
    vertices_ijk, faces, normals, values = (
        marching_cubes(
            sdf,
            level=0.0,
            allow_degenerate=False
        )
    )

    # Map vertices to DICOM patient coordinates
    vertices_xyz = map_vertices_to_patient_coordinates(
        vertices_ijk,
        x,
        y,
        z
    )

    # PyVista triangle format
    faces_pv = np.column_stack((
        np.full(
            len(faces),
            3,
            dtype=np.int64
        ),
        faces.astype(np.int64)
    )).ravel()

    mesh = pv.PolyData(
        vertices_xyz,
        faces_pv
    )

    mesh = mesh.clean()

    # Additional mesh smoothing
    if mesh_iterations > 0:

        mesh = mesh.smooth(
            n_iter=mesh_iterations,
            relaxation_factor=relaxation,
            boundary_smoothing=False
        )

    # Recalculate normals
    mesh = mesh.compute_normals(
        consistent_normals=True,
        auto_orient_normals=True,
        split_vertices=False
    )

    return mesh, spacing


# ============================================================
# EJECTION FRACTION VERSUS FRAME (2D plot under the 3D view)
# ============================================================


def ejection_fraction_curve(volumes, ed_index):
    """Ejection fraction reached at every frame: (EDV - V(frame)) / EDV * 100 %.

    It is 0 % at end diastole and rises to the overall ejection fraction at end systole; later
    frames fall back towards 0 % as the ventricle refills."""
    volumes = np.asarray(volumes, dtype=np.float64)
    edv = float(volumes[int(ed_index)])
    if edv <= 0:
        raise ValueError("The end-diastolic cavity volume is zero; check the segmentation.")
    return (edv - volumes) / edv * 100.0


def ejection_fraction_summary(volumes, ed_index):
    """EDV, ESV (mm^3), the frame index of ES and the overall ejection fraction (%)."""
    volumes = np.asarray(volumes, dtype=np.float64)
    edv = float(volumes[int(ed_index)])
    es_index = int(np.argmin(volumes))
    esv = float(volumes[es_index])
    fraction = (edv - esv) / edv * 100.0 if edv > 0 else float("nan")
    return edv, esv, es_index, fraction


MYOCARDIAL_DENSITY = 1.05  # g/mL, the usual density of myocardium


def dicom_heart_rate(source_files):
    """Heart rate (bpm) recorded in the DICOM header of the first readable file: Heart Rate
    (0018,1088), else 60 000 / Nominal Interval (0018,1062, ms). None when neither is there."""
    try:
        import pydicom
    except Exception:  # noqa: BLE001
        return None
    for name in source_files or []:
        path = Path(str(name))
        if not path.is_file():
            continue
        try:
            header = pydicom.dcmread(str(path), stop_before_pixels=True)
            rate = float(getattr(header, "HeartRate", 0) or 0)
            if rate > 0:
                return rate
            interval = float(getattr(header, "NominalInterval", 0) or 0)
            return 60000.0 / interval if interval > 0 else None
        except Exception:  # noqa: BLE001
            continue
    return None


def heart_kpis(volumes, ed_index, myocardium_mm3=None, times_ms=None, frames=None, header_rate=None):
    """Left-ventricle summary numbers (volumes in mL, mass in g) from the cavity volume of every
    frame (mm^3), the ED frame index, the myocardial volume at ED (mm^3) and the trigger times (ms).
    Anything that cannot be worked out is None."""
    edv, esv, es_index, fraction = ejection_fraction_summary(volumes, ed_index)
    edv_ml, esv_ml = edv / 1000.0, esv / 1000.0
    stroke = edv_ml - esv_ml
    rate = None
    if times_ms is not None and len(times_ms) >= 2:
        step = float(np.median(np.diff(np.sort(np.asarray(times_ms, dtype=np.float64)))))
        if step > 0:  # the frames cover one heart beat: R-R interval = frame spacing x frames
            rate = 60000.0 / (step * len(times_ms))
    mass = None if myocardium_mm3 is None else myocardium_mm3 / 1000.0 * MYOCARDIAL_DENSITY
    return {
        "EDV_FRAME": None if frames is None else int(frames[int(ed_index)]),
        "ESV_FRAME": None if frames is None else int(frames[es_index]),
        "EDV": edv_ml, "ESV": esv_ml, "SV": stroke, "EF": fraction, "HR": rate,
        "CO": None if rate is None else stroke * rate / 1000.0,
        "HR_DICOM": header_rate,
        "CO_DICOM": None if not header_rate else stroke * header_rate / 1000.0,
        "LVM": mass,
        "CONC": None if mass is None or edv_ml <= 0 else mass / edv_ml,
    }


KPI_ROWS = (
    ("EDV", "End-diastolic volume (EDV) [mL]", "{:.1f}",
     "Cavity volume of the left ventricle at end diastole (largest volume)."),
    ("ESV", "End-systolic volume (ESV) [mL]", "{:.1f}",
     "Cavity volume at end systole (smallest volume)."),
    ("SV", "Stroke volume (SV) [mL]", "{:.1f}", "EDV - ESV: the blood pumped out per beat."),
    ("EF", "Ejection fraction (EF) [%]", "{:.1f}", "SV / EDV x 100."),
    ("HR", "Heart rate from trigger times (HR) [bpm]", "{:.0f}",
     "Estimated from the trigger times: 60 000 ms / (frame spacing x number of frames)."),
    ("HR_DICOM", "Heart rate from DICOM header (HR) [bpm]", "{:.0f}",
     "Recorded by the scanner: Heart Rate (0018,1088) or 60 000 / Nominal Interval (0018,1062)."),
    ("CO", "Cardiac output from trigger-time HR (CO) [L/min]", "{:.2f}", "SV x trigger-time heart rate."),
    ("CO_DICOM", "Cardiac output from DICOM HR (CO) [L/min]", "{:.2f}", "SV x DICOM heart rate."),
    ("LVM", "Myocardial mass (LVM) [g]", "{:.1f}",
     "LV wall volume at ED x 1.05 g/mL. Papillary muscles are not part of the segmentation, so "
     "this is the compact wall only."),
    ("CONC", "Mass-to-volume ratio (concentricity) [g/mL]", "{:.2f}", "LVM / EDV."),
)


def nearest_frame_index(frames, value):
    """Index of the frame number in `frames` closest to `value`."""
    frames = np.asarray(frames, dtype=np.float64)
    return int(np.argmin(np.abs(frames - float(value))))


class EfPlot(QWidget):
    """Line plot of ejection fraction against frame, with a marker per result at the shown frame.
    Click or drag in the plot to pick a frame. Drawn with QPainter, so no plotting package needed."""

    frame_picked = pyqtSignal(float)
    COLOURS = {"A": "#2f6fe0", "B": "#f08c1e"}

    def __init__(self):
        super().__init__()
        self.curves = {}   # key -> (x values, ef %)
        self.cursors = {}  # key -> x value of the frame shown now
        self.names = {}
        self.x_mode = "frame"  # 'frame' or 'cycle' (0 = ED, 1 = ES, 2 = ED again)
        self.setMinimumHeight(170)
        self.setMouseTracking(True)  # hovering a curve point shows its exact value

    def set_data(self, curves, cursors, names, x_mode="frame"):
        self.curves, self.cursors, self.names, self.x_mode = curves, cursors, names, x_mode
        self.update()

    def x_ticks(self):
        """[(x value, label)] for the horizontal axis."""
        if self.x_mode == "cycle":
            return [(0.0, "ED 0"), (0.5, "0.5"), (1.0, "ES 1"), (1.5, "1.5"), (2.0, "ED 2")]
        frames = sorted({int(f) for frames_, _ in self.curves.values() for f in frames_})
        step = max(1, len(frames) // 10)
        return [(float(f), str(f + 1)) for f in frames[::step]]

    def x_title(self):
        return ("Position in the cardiac cycle (0 = end diastole, 1 = end systole)"
                if self.x_mode == "cycle" else "Frame (cardiac phase)")

    # --- geometry shared by painting and mouse picking ---
    def _plot_rect(self):
        return QRectF(58, 14, max(self.width() - 58 - 16, 10), max(self.height() - 14 - 38, 10))

    def _ranges(self):
        if self.x_mode == "cycle":
            values = [v for _, values_ in self.curves.values() for v in values_]
            y0, y1 = (min(0.0, float(min(values))), max(float(max(values)), 1.0)) if values else (0.0, 100.0)
            pad = 0.08 * (y1 - y0)
            return (0.0, 2.0), (y0 - (pad if y0 < 0 else 0.0), y1 + pad)
        frames = [f for frames_, _ in self.curves.values() for f in frames_]
        values = [v for _, values_ in self.curves.values() for v in values_]
        if not frames:
            return (0.0, 1.0), (0.0, 100.0)
        x0, x1 = float(min(frames)), float(max(frames))
        if x1 <= x0:
            x1 = x0 + 1.0
        y0, y1 = min(0.0, float(min(values))), max(float(max(values)), 1.0)
        pad = 0.08 * (y1 - y0)
        return (x0, x1), (y0 - (pad if y0 < 0 else 0.0), y1 + pad)

    def frame_at(self, x):
        rect = self._plot_rect()
        (x0, x1), _ = self._ranges()
        fraction = min(max((x - rect.left()) / rect.width(), 0.0), 1.0)
        return x0 + fraction * (x1 - x0)

    def mousePressEvent(self, event):
        if self.curves:
            self.frame_picked.emit(self.frame_at(event.x()))

    def point_at(self, x, y, radius=10.0):
        """(key, x value, ef %) of the curve point nearest to the pixel (x, y), or None."""
        rect = self._plot_rect()
        (x0, x1), (y0, y1) = self._ranges()
        best, best_distance = None, radius
        for key, (frames, values) in self.curves.items():
            for f, v in zip(frames, values):
                px = rect.left() + (f - x0) / (x1 - x0) * rect.width()
                py = rect.bottom() - (v - y0) / (y1 - y0) * rect.height()
                distance = ((px - x) ** 2 + (py - y) ** 2) ** 0.5
                if distance <= best_distance:
                    best, best_distance = (key, float(f), float(v)), distance
        return best

    def hover_text(self, point):
        key, x, value = point
        return f"{value:.2f} %"

    def mouseMoveEvent(self, event):
        if not self.curves:
            return
        if event.buttons() & Qt.LeftButton:
            self.frame_picked.emit(self.frame_at(event.x()))
            return
        point = self.point_at(event.x(), event.y())
        if point is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(event.globalPos(), self.hover_text(point), self)

    def paintEvent(self, _event):
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.fillRect(self.rect(), QColor("#ffffff"))
            rect = self._plot_rect()
            (x0, x1), (y0, y1) = self._ranges()

            def px(x):
                return rect.left() + (x - x0) / (x1 - x0) * rect.width()

            def py(y):
                return rect.bottom() - (y - y0) / (y1 - y0) * rect.height()

            small = QFont()
            small.setPointSize(8)
            painter.setFont(small)
            grid, text = QColor("#e4d6d6"), QColor("#554444")
            for i in range(6):  # horizontal grid and % labels
                value = y0 + (y1 - y0) * i / 5.0
                painter.setPen(QPen(grid, 1))
                painter.drawLine(QPointF(rect.left(), py(value)), QPointF(rect.right(), py(value)))
                painter.setPen(text)
                painter.drawText(QRectF(0, py(value) - 8, rect.left() - 6, 16),
                                 Qt.AlignRight | Qt.AlignVCenter, f"{value:.0f}")
            for tick, tick_label in self.x_ticks():  # horizontal axis ticks
                painter.setPen(QPen(grid, 1))
                painter.drawLine(QPointF(px(tick), rect.top()), QPointF(px(tick), rect.bottom()))
                painter.setPen(text)
                painter.drawText(QRectF(px(tick) - 24, rect.bottom() + 3, 48, 14),
                                 Qt.AlignHCenter | Qt.AlignTop, tick_label)
            painter.setPen(QPen(QColor("#885555"), 1.5))
            painter.drawRect(rect)
            painter.setPen(text)
            painter.drawText(QRectF(rect.left(), rect.bottom() + 18, rect.width(), 16),
                             Qt.AlignHCenter | Qt.AlignVCenter, self.x_title())
            painter.save()
            painter.translate(12, rect.center().y())
            painter.rotate(-90)
            painter.drawText(QRectF(-rect.height() / 2, -8, rect.height(), 16),
                             Qt.AlignHCenter | Qt.AlignVCenter, "Ejection fraction (%)")
            painter.restore()

            if not self.curves:
                painter.drawText(rect, Qt.AlignCenter, "No segmented data")
                return
            for key, (frames, values) in self.curves.items():
                colour = QColor(self.COLOURS.get(key, "#444444"))
                points = [QPointF(px(f), py(v)) for f, v in zip(frames, values)]
                painter.setPen(QPen(colour, 2))
                for a, b in zip(points[:-1], points[1:]):
                    painter.drawLine(a, b)
                painter.setBrush(colour)
                for point in points:
                    painter.drawEllipse(point, 2.5, 2.5)
                painter.setBrush(Qt.NoBrush)
            for key, frame in self.cursors.items():  # the frame shown in the 3D view
                colour = QColor(self.COLOURS.get(key, "#444444"))
                frames, values = self.curves.get(key, ([], []))
                pen = QPen(colour, 1.5, Qt.DashLine)
                painter.setPen(pen)
                painter.drawLine(QPointF(px(frame), rect.top()), QPointF(px(frame), rect.bottom()))
                if len(frames):
                    i = nearest_frame_index(frames, frame)
                    painter.setPen(QPen(colour, 2))
                    painter.setBrush(QColor("#ffffff"))
                    painter.drawEllipse(QPointF(px(frames[i]), py(values[i])), 6, 6)
                    painter.setBrush(Qt.NoBrush)
            legend_y = rect.top() + 6  # legend, top right
            for key in self.curves:
                painter.setPen(QPen(QColor(self.COLOURS.get(key, "#444444")), 3))
                painter.drawLine(QPointF(rect.right() - 150, legend_y + 6), QPointF(rect.right() - 130, legend_y + 6))
                painter.setPen(text)
                painter.drawText(QRectF(rect.right() - 126, legend_y - 2, 124, 16),
                                 Qt.AlignLeft | Qt.AlignVCenter, str(self.names.get(key, key))[:22])
                legend_y += 16
        finally:
            painter.end()


# ============================================================
# VIEWER TAB
# ============================================================


RADIAL_STRAIN_NAME = "Radial strain (i.e. thickening)"

STRAIN_KEYS = {
    "Maximum principal strain": "Strain_MaxPrincipal_pct",
    "Minimum principal strain": "Strain_MinPrincipal_pct",
    "Strain patient X": "Strain_PatientX_pct",
    "Strain patient Y": "Strain_PatientY_pct",
    "Strain patient Z": "Strain_PatientZ_pct",
    "Volumetric strain": "Strain_Volumetric_pct",
    RADIAL_STRAIN_NAME: "Strain_Radial_pct",
    "Circumferential strain": "Strain_Circumferential_pct",
    "Longitudinal strain": "Strain_Longitudinal_pct",
}


DISPLACEMENT_KEYS = {
    "Displacement magnitude": "Displacement_Magnitude_mm",
    "Displacement X": "Displacement_X_mm",
    "Displacement Y": "Displacement_Y_mm",
    "Displacement Z": "Displacement_Z_mm",
}


# displacement split along the cavity axes (curves only; these are not surface colourings)
COMPONENT_KEYS = {
    "Displacement radial (outward +, inward -)": "Displacement_Radial_mm",
    "Displacement along the long axis (towards the last slice +)": "Displacement_Axial_mm",
    "Displacement around the axis (twist)": "Displacement_Circumferential_mm",
    "Radial displacement as % of the ED radius": "Displacement_RadialPct",
}
RADIAL_PCT_NAME = "Radial displacement as % of the ED radius"
FIELD_KEYS = {**STRAIN_KEYS, **DISPLACEMENT_KEYS, **COMPONENT_KEYS}   # menu text -> field name
METHOD_NAMES = {"outline": "Polar mapping", "feature": "Feature tracking", "segmentation": "Contour-based Demons",
                "image": "Intensity-based Demons"}
NO_DISPLACEMENT_REASON = "No displacement field has been computed for this result. Run the Displacement tab first."


def field_reasons(status):
    """Which strain / displacement quantities a result offers. status: {'exists', 'method', 'wall'} as
    ViewerTab.displacement_status gives it. Returns {menu text: None (available) or the reason why not}."""
    reasons = {name: None for name in FIELD_KEYS}
    if not status["exists"]:
        return {name: NO_DISPLACEMENT_REASON for name in FIELD_KEYS}
    if status["method"] in ("outline", "feature"):
        name_ = METHOD_NAMES[status["method"]]
        why = (name_ + " moves the points within each slice only: there is no movement "
               "along the long axis%s.")
        for name, key in FIELD_KEYS.items():
            if key == "Strain_Longitudinal_pct":
                reasons[name] = why % ", so no longitudinal strain"
            elif key == "Displacement_Axial_mm":
                reasons[name] = why % ""
            elif key == "Displacement_Circumferential_mm" and status["method"] == "outline":
                reasons[name] = ("Polar mapping keeps every point at its angle around the cavity, "
                                 "so there is no twist.")
            elif key == "Strain_Volumetric_pct":
                reasons[name] = (name_ + " has no movement across slices, so this would only be "
                                 "the change of area, not of volume.")
            elif key == "Strain_Radial_pct" and not status.get("wall", True):
                reasons[name] = ("Radial strain is the thickening of the wall, and this result has no wall "
                                 "(cavity-only segmentation).")
    return reasons


def local_basis(points, ed_data):
    """Unit vectors at surface points of the ED cavity: radial (away from the long axis), axial (along
    the centreline, towards higher slice numbers) and circumferential (axial x radial). The same
    centreline as the anatomical strain uses. Returns (radial, axial, circumferential, radius): three
    (n, 3) arrays and the distance of each point from the axis in mm."""
    centers, tangent = _lv_centerline_from_cavity(ed_data)
    grid = [np.asarray(ed_data[name], dtype=np.float64) for name in "xyz"]
    origin = np.array([g[0, 0, 0] for g in grid])
    step = np.array([g[1, 0, 0] for g in grid]) - origin
    spacing = float(np.linalg.norm(step))
    if spacing <= 1e-9:
        raise ValueError("the slices have no spacing")
    points = np.asarray(points, dtype=np.float64)
    position = np.clip(((points - origin) @ (step / spacing)) / spacing, 0.0, len(centers) - 1.0)
    index = np.arange(len(centers), dtype=np.float64)
    centre = np.stack([np.interp(position, index, centers[:, c]) for c in range(3)], axis=1)
    axial = np.stack([np.interp(position, index, tangent[:, c]) for c in range(3)], axis=1)
    axial /= np.maximum(np.linalg.norm(axial, axis=1, keepdims=True), 1e-12)
    offset = points - centre
    radial = offset - np.sum(offset * axial, axis=1, keepdims=True) * axial
    radius = np.linalg.norm(radial, axis=1)
    radial /= np.maximum(radius[:, None], 1e-12)
    return radial, axial, np.cross(axial, radial), radius


def cached(cache, key, loader, limit):
    """Tiny LRU: keeps memory bounded when scrubbing through ~50 phases."""
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    value = loader()
    cache[key] = value
    while len(cache) > limit:
        cache.popitem(last=False)
    return value


INFO_HEADERS = ("Patient", "Surface", "Phase", "ED reference", "Slices", "Points", "Triangles", "Non-LV masks")


def slice_text(mask):
    """'n of N': the short-axis slices that hold this surface (any voxel of its mask) of all slices in the stack."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        return "-"
    return f"{int(mask.reshape(mask.shape[0], -1).any(axis=1).sum())} of {mask.shape[0]}"
DISTANCE_HEADERS = ("Surface", "Mean (mm)", "95th percentile (mm)", "Max (mm)")
BOX_STYLE = ("border: 1px solid #b98a8a; border-radius: 3px; background: #ffffff; padding: 2px 8px;")

BAR_MIN_WIDTH, BAR_MIN_HEIGHT = 0.015, 0.05  # smallest colour bar, as fractions of the window


def bar_zone(rect, x, y, tol_x, tol_y):
    """Where a point (window fractions, y up) touches the colour bar rect (x, y, width, height):
    None (not on it), 'move' (the middle) or 'resize:<t|b><l|r>' (near a corner)."""
    bx, by, bw, bh = rect
    if not (bx - tol_x <= x <= bx + bw + tol_x and by - tol_y <= y <= by + bh + tol_y):
        return None
    horizontal = ("l" if abs(x - bx) < abs(x - (bx + bw)) else "r") \
        if (x <= bx + tol_x or x >= bx + bw - tol_x) else ""
    vertical = ("b" if abs(y - by) < abs(y - (by + bh)) else "t") \
        if (y <= by + tol_y or y >= by + bh - tol_y) else ""
    return f"resize:{vertical}{horizontal}" if (horizontal and vertical) else "move"


def bar_drag(rect, zone, dx, dy):
    """The colour bar rect after dragging by (dx, dy) window fractions (y up)."""
    bx, by, bw, bh = rect
    if zone == "move":
        return (bx + dx, by + dy, bw, bh)
    vertical, horizontal = zone[-2], zone[-1]
    if horizontal == "r":
        bw = max(bw + dx, BAR_MIN_WIDTH)
    else:
        new = max(bw - dx, BAR_MIN_WIDTH)
        bx, bw = bx + bw - new, new
    if vertical == "t":
        bh = max(bh + dy, BAR_MIN_HEIGHT)
    else:
        new = max(bh - dy, BAR_MIN_HEIGHT)
        by, bh = by + bh - new, new
    return (bx, by, bw, bh)


class LegendBar(QWidget):
    """Colour key of the 3D scene, a fixed strip above the ejection-fraction plot:
    round colour dots with their names."""

    def __init__(self):
        super().__init__()
        self._row = QBoxLayout(QBoxLayout.LeftToRight, self)
        self._row.setContentsMargins(8, 2, 8, 2)
        self._row.setSpacing(12)
        self.setVisible(False)

    def set_entries(self, entries):
        while self._row.count():
            item = self._row.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        for name, colour in entries:
            entry = QWidget()
            line = QBoxLayout(QBoxLayout.LeftToRight, entry)
            line.setContentsMargins(0, 0, 0, 0)
            line.setSpacing(6)
            dot = QLabel()
            dot.setFixedSize(14, 14)
            dot.setStyleSheet(f"background-color: {colour}; border-radius: 7px; "
                              "border: 1px solid rgba(0, 0, 0, 90);")
            text = QLabel(name)
            text.setStyleSheet("background: transparent;")
            line.addWidget(dot)
            line.addWidget(text)
            self._row.addWidget(entry)
        self._row.addStretch(1)
        self.setVisible(bool(entries))


class KpiDialog(QDialog):
    """Heart KPI Summary: a table of left-ventricle numbers (one column per result) above the
    ejection-fraction plot, which lives here and not in the main window."""

    def __init__(self, parent, ef_panel):
        super().__init__(parent)
        self.setWindowTitle("Heart KPI Summary")
        self.setModal(False)
        self.resize(760, 640)
        layout = QVBoxLayout(self)
        self.table = QGridLayout()
        self.table.setHorizontalSpacing(4)
        self.table.setVerticalSpacing(3)
        layout.addLayout(self.table)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        ef_panel.setMaximumHeight(16777215)
        ef_panel.setMinimumHeight(300)
        layout.addWidget(ef_panel, 1)

    def show_values(self, names, kpis, note=""):
        """names: patient names; kpis: one heart_kpis() dict (or None) per name."""
        while self.table.count():
            item = self.table.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        head = QLabel("Left ventricle")
        head.setStyleSheet("font-weight: bold;")
        self.table.addWidget(head, 0, 0)
        for column, name in enumerate(names, start=1):
            label = QLabel(name_html(name))
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("QLabel { color: #8b0000; }")
            self.table.addWidget(label, 0, column)
        rows = [r for r in KPI_ROWS  # DICOM rows only when some result has them
                if not r[0].endswith("_DICOM")
                or any(v and v.get(r[0]) for v in kpis)]
        for row, (key, text, fmt, tip) in enumerate(rows, start=1):
            title = QLabel(text)
            title.setToolTip(tip)
            self.table.addWidget(title, row, 0)
            for column, values in enumerate(kpis, start=1):
                value = None if values is None else values.get(key)
                text = "n/a" if value is None else fmt.format(value)
                frame = None if values is None else values.get(key + "_FRAME")
                if value is not None and frame is not None:
                    text += f"  (frame {int(frame) + 1:02d})"
                extra = None if values is None else values.get(key + "_NOTE")
                if value is not None and extra:
                    text += f"  ({extra})"
                label = QLabel(text)
                label.setAlignment(Qt.AlignCenter)
                label.setMinimumWidth(110)
                label.setStyleSheet(BOX_STYLE)
                label.setToolTip(tip)
                self.table.addWidget(label, row, column)
        self.table.setColumnStretch(0, 2)
        for column in range(1, len(names) + 1):
            self.table.setColumnStretch(column, 1)
        self.note.setText(note)


def colour_map(name, clim=None):
    """The one colour map family used everywhere: coolwarm, with grey at 0 whatever the limits are.
    'coolwarm': blue negative, red positive; 'coolwarm_r': the other way round;
    'coolwarm_upper': grey (0) to red, for quantities that cannot be negative (magnitudes, distances).
    With clim = (low, high) the map is stretched on each side of 0 separately, so asymmetric limits keep
    grey exactly at 0 (blue fills the range below 0, red the range above)."""
    import matplotlib
    from matplotlib.colors import ListedColormap
    base = matplotlib.colormaps["coolwarm"]
    if name == "coolwarm_upper":
        return ListedColormap(base(np.linspace(0.5, 1.0, 256)), name="coolwarm_upper")
    reverse = name == "coolwarm_r"
    if clim is None:
        return matplotlib.colormaps[name]
    low, high = float(clim[0]), float(clim[1])
    fraction = min(max(-low / (high - low), 0.0), 1.0) if high > low else 0.5       # where 0 sits on the bar
    t = np.linspace(0.0, 1.0, 512)
    below = 0.5 * t / max(fraction, 1e-9)
    above = 0.5 + 0.5 * (t - fraction) / max(1.0 - fraction, 1e-9)
    position = np.clip(np.where(t < fraction, below, above), 0.0, 1.0)
    colours = base(1.0 - position if reverse else position)
    return ListedColormap(colours, name=name + "_stretched")


class ColourScaleDialog(QDialog):
    """Limits and label of the colour bar. The colour map is always coolwarm with grey at 0: signed quantities
    take a lower and an upper limit (they need not be equal; each side of 0 is stretched over its own range),
    quantities that cannot be negative take an upper limit (the scale runs from 0 to it)."""

    def __init__(self, parent, title, limits, signed, size=(0.05, 0.6)):
        super().__init__(parent)
        self.setWindowTitle("Colour scale")
        self.signed = bool(signed)
        layout = QVBoxLayout(self)
        self.title_edit = QLineEdit(title)  # the label shown next to the colour bar
        self.low, self.limit = QDoubleSpinBox(), QDoubleSpinBox()
        self.low.setRange(-1e9, -1e-6)
        self.low.setDecimals(3)
        self.low.setValue(-float(max(abs(limits[0]), 1e-6)) if limits[0] < 0 else -float(max(abs(limits[1]), 1e-6)))
        self.low.setToolTip("Lower limit (negative). Grey stays at 0; the blue/red range below 0 is stretched to it.")
        self.limit.setRange(1e-6, 1e9)
        self.limit.setDecimals(3)
        self.limit.setValue(float(max(abs(limits[1]), 1e-6)))
        self.limit.setToolTip("Upper limit. Grey is always 0. " + (
            "The colours above 0 are stretched to this value." if self.signed else "The scale runs from 0 to this value."))
        self.bar_width, self.bar_height = QDoubleSpinBox(), QDoubleSpinBox()  # size of the bar, % of the window
        for spin, value, (low, high) in ((self.bar_width, size[0], (1, 40)), (self.bar_height, size[1], (5, 95))):
            spin.setRange(low, high)
            spin.setDecimals(1)
            spin.setSuffix(" %")
            spin.setValue(round(float(value) * 100, 1))
        rows = [("Label", self.title_edit)]
        if self.signed:
            rows.append(("Lower limit (negative)", self.low))
        rows += [("Upper limit", self.limit), ("Bar width", self.bar_width), ("Bar height", self.bar_height)]
        for caption, widget in rows:
            row = QHBoxLayout()
            row.addWidget(QLabel(caption), 1)
            row.addWidget(widget, 2)
            layout.addLayout(row)
        self.reset_requested = False
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        reset = buttons.addButton("Reset to default", QDialogButtonBox.ResetRole)
        reset.clicked.connect(self._reset)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _reset(self):
        self.reset_requested = True
        self.accept()

    def values(self):
        upper = float(self.limit.value())
        lower = float(self.low.value()) if self.signed else 0.0
        return (lower, upper), self.title_edit.text().strip()

    def size(self):
        """Width and height of the colour bar as fractions of the 3D window."""
        return self.bar_width.value() / 100.0, self.bar_height.value() / 100.0


def fill_slice_gaps(mask, gap):
    """Close holes of up to `gap` slices in a stack: a voxel that is empty in a slice but filled in the slices
    above and below (within reach) becomes filled. Short-axis stacks have 8 mm slices 10 mm apart, and a slice where
    the wall was missed or drawn thin leaves a slit in the surface. Nothing already filled is ever removed."""
    mask = np.asarray(mask, dtype=bool)
    if gap < 1 or mask.shape[0] < 3:
        return mask
    reach = (int(gap) + 1) // 2
    from scipy.ndimage import binary_closing
    padded = np.pad(mask, ((reach, reach), (0, 0), (0, 0)))
    closed = binary_closing(padded, structure=np.ones((2 * reach + 1, 1, 1), bool))
    return closed[reach:-reach] | mask


def refine_by_outline(phase_data, shift, use, rounds=6, max_extra_mm=8.0):
    """Second stage of slice_alignment: each slice (heart outline = wall + cavity) is moved a little further so that
    its outline lies on the average outline of the two slices next to it. This catches what the cavity centres
    miss (the wall outline itself, a slice that is off but whose centre happens to be near the curve). The extra
    move is limited, and its overall trend along the stack is removed so the heart's own tilt stays."""
    from scipy.ndimage import shift as nd_shift
    mask = (np.asarray(phase_data["inner"], dtype=bool) | np.asarray(phase_data["outer"], dtype=bool)).astype(np.float32)
    x, y, z = (np.asarray(phase_data[name], dtype=np.float64) for name in "xyz")
    n_slices, n_rows, n_cols = mask.shape
    mid = (slice(None), n_rows // 2, n_cols // 2)
    e_row = np.stack([a[:, min(n_rows // 2 + 1, n_rows - 1), n_cols // 2] - a[:, n_rows // 2, n_cols // 2] for a in (x, y, z)], axis=1)
    e_col = np.stack([a[:, n_rows // 2, min(n_cols // 2 + 1, n_cols - 1)] - a[:, n_rows // 2, n_cols // 2] for a in (x, y, z)], axis=1)
    basis = np.stack([e_row[use].mean(axis=0), e_col[use].mean(axis=0)], axis=1)   # (3, 2): mm per pixel step
    if np.linalg.matrix_rank(basis) < 2:
        return shift
    pixel_mm = float(np.mean(np.linalg.norm(basis, axis=0)))
    to_pixels = np.linalg.pinv(basis)                         # 3 -> (rows, cols)
    start = shift @ to_pixels.T                               # (slices, 2) pixels, from the first stage
    move = start.copy()
    limit = max_extra_mm / max(pixel_mm, 1e-6)
    has = mask.reshape(n_slices, -1).sum(axis=1) >= 30
    for _ in range(rounds):
        for k in use:
            neighbours = [j for j in (k - 1, k + 1) if 0 <= j < n_slices and has[j]]
            if not neighbours:
                continue
            reference = np.mean([nd_shift(mask[j], move[j], order=1, mode="constant") for j in neighbours], axis=0)
            spectrum = np.fft.rfft2(reference) * np.conj(np.fft.rfft2(mask[k]))
            corr = np.fft.fftshift(np.fft.irfft2(spectrum, s=mask[k].shape))
            peak = np.unravel_index(np.argmax(corr), corr.shape)
            sub = []
            for axis in range(2):                              # sub-pixel position of the peak (parabola)
                p = list(peak)
                lo, hi = list(p), list(p)
                lo[axis] = max(p[axis] - 1, 0)
                hi[axis] = min(p[axis] + 1, corr.shape[axis] - 1)
                a, b, c = corr[tuple(lo)], corr[tuple(p)], corr[tuple(hi)]
                denominator = a - 2 * b + c
                sub.append(float(peak[axis] - corr.shape[axis] // 2) + (0.5 * (a - c) / denominator if abs(denominator) > 1e-9 else 0.0))
            wanted = np.array(sub)                             # where the slice has to go to match the neighbours
            move[k] = np.clip(0.5 * move[k] + 0.5 * wanted, start[k] - limit, start[k] + limit)
    extra = move - start                                      # what stage 2 added
    t = shift_offset = np.asarray(phase_data.get("_offset", np.arange(n_slices)), dtype=np.float64)
    design = np.vander((t[use] - t[use].mean()) / max(float(np.ptp(t[use])), 1e-9), 2)
    for column in range(2):                                   # remove the trend: keep the heart's own tilt
        coef, *_ = np.linalg.lstsq(design, extra[use, column], rcond=None)
        extra[:, column] -= np.vander((t - t[use].mean()) / max(float(np.ptp(t[use])), 1e-9), 2) @ coef
    for column in range(2):
        extra[:, column] = np.interp(t, t[use], extra[use, column])
    return shift + extra @ basis.T


def slice_alignment(phase_data, min_voxels=30):
    """Offsets between the slices of a short-axis stack (each slice is a separate breath-hold, so the heart sits
    a little differently in every slice), from the cavity centres of one phase (the ED phase).
    A smooth, gently curved line (the long axis) is fitted through the cavity centres of all slices (robust to a
    slice that is off, weighted by cavity size); every slice is then moved IN ITS PLANE onto that line.
    Returns None when there are too few slices with a cavity, else a dict with
      'offset' (slice,): position of every slice along the through-plane axis (mm, relative to the first),
      'shift' (slice, 3): the move of every slice in patient mm (slices without a cavity: from their neighbours),
      'origin' (3,): position of the first slice, 'normal' (3,): through-plane direction,
      'largest_mm', 'mean_mm': size of the shifts."""
    inner = np.asarray(phase_data["inner"], dtype=bool)
    x, y, z = (np.asarray(phase_data[name], dtype=np.float64) for name in "xyz")
    n_slices = inner.shape[0]
    if n_slices < 3:
        return None
    centre_row, centre_col = inner.shape[1] // 2, inner.shape[2] // 2
    plane = np.stack([x[:, centre_row, centre_col], y[:, centre_row, centre_col], z[:, centre_row, centre_col]], axis=1)
    normal = plane[-1] - plane[0]
    if np.linalg.norm(normal) < 1e-9:
        return None
    normal = normal / np.linalg.norm(normal)
    offset = (plane - plane[0]) @ normal
    counts = inner.reshape(n_slices, -1).sum(axis=1)
    use = np.nonzero(counts >= min_voxels)[0]
    if len(use) < 3:
        return None
    centres = np.zeros((n_slices, 3))
    for k in use:
        m = inner[k]
        centres[k] = [x[k][m].mean(), y[k][m].mean(), z[k][m].mean()]
    t_use = offset[use]
    pts = centres[use]
    degree = 2 if len(use) >= 6 else 1                       # a gently curved axis; a line when there are few slices
    base_weight = np.sqrt(counts[use].astype(np.float64))
    weight = base_weight.copy()
    tn = (t_use - t_use.mean()) / max(float(np.ptp(t_use)), 1e-9)
    design = np.vander(tn, degree + 1)
    for _ in range(8):                                       # weighted curve fit, off slices down-weighted
        w = np.sqrt(weight)[:, None]
        coef, *_ = np.linalg.lstsq(design * w, pts * w, rcond=None)
        fitted = design @ coef
        residual = np.linalg.norm(pts - fitted, axis=1)
        scale = 1.5 * float(np.median(residual)) + 0.5       # mm
        weight = base_weight / (1.0 + (residual / scale) ** 2)
    shift = np.zeros((n_slices, 3))
    for i, k in enumerate(use):
        move = fitted[i] - centres[k]
        shift[k] = move - float(move @ normal) * normal      # in the plane of the slice
    for column in range(3):                                  # slices without a cavity follow their neighbours
        shift[:, column] = np.interp(offset, offset[use], shift[use, column])
    phase_data = dict(phase_data, _offset=offset)
    shift = refine_by_outline(phase_data, shift, use)        # second stage: match the outlines of neighbouring slices
    size = np.linalg.norm(shift[use], axis=1)
    return {"offset": offset, "shift": shift, "origin": plane[0], "normal": normal,
            "largest_mm": float(size.max()), "mean_mm": float(size.mean())}


def apply_slice_alignment(points, alignment):
    """Points (N, 3) moved with the shift of the slice they lie in (linear between slices)."""
    if alignment is None:
        return points
    points = np.asarray(points, dtype=np.float64)
    along = (points - alignment["origin"]) @ alignment["normal"]
    moved = np.stack([np.interp(along, alignment["offset"], alignment["shift"][:, c]) for c in range(3)], axis=1)
    return (points + moved).astype(np.float32 if getattr(points, "dtype", None) == np.float32 else np.float64)


def vertex_areas(mesh):
    """Area share of every vertex (a third of each triangle around it), in mm^2."""
    surface = mesh if mesh.is_all_triangles else mesh.triangulate()
    points = np.asarray(surface.points, dtype=np.float64)
    triangles = np.asarray(surface.faces).reshape(-1, 4)[:, 1:]
    a, b, c = (points[triangles[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    weights = np.zeros(len(points))
    for i in range(3):
        np.add.at(weights, triangles[:, i], area / 3.0)
    return weights


def lateral_weights(mesh, axis, spacing_mm, max_axial=0.85, trim_slices=0):
    """Vertex weights (area shares) with the flat ends of a surface left out.

    The surface of a segmented cavity is closed at the first and last slice by flat caps; radial and
    circumferential strain mean nothing there. Only the truly flat ends go: a vertex is dropped when its
    normal points almost along the through-plane axis (|n . axis| > max_axial, within about 32 degrees)
    and it lies within half a slice of either end of the surface along that axis. The side wall, the rim
    next to a cap and the curved apex stay. Returns (weights, number of vertices dropped)."""
    surface = mesh if mesh.is_all_triangles else mesh.triangulate()
    points = np.asarray(surface.points, dtype=np.float64)
    triangles = np.asarray(surface.faces).reshape(-1, 4)[:, 1:]
    a, b, c = (points[triangles[:, i]] for i in range(3))
    face = np.cross(b - a, c - a)                    # length = 2 x area, direction = normal
    normals = np.zeros_like(points)
    for i in range(3):
        np.add.at(normals, triangles[:, i], face)
    length = np.linalg.norm(normals, axis=1)
    normals = normals / np.where(length > 0, length, 1.0)[:, None]
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    along = points @ axis
    flat = np.abs(normals @ axis) > max_axial
    at_end = (along <= along.min() + 0.5 * spacing_mm) | (along >= along.max() - 0.5 * spacing_mm)
    keep = ~(flat & at_end)
    if trim_slices > 0:        # whole slices at each end, whatever the normal
        band = (trim_slices + 0.5) * spacing_mm
        keep &= (along > along.min() + band) & (along < along.max() - band)
    weights = vertex_areas(mesh) * keep
    return weights, int((~keep).sum())


def surface_statistics(values, weights):
    """(area-weighted mean, area-weighted standard deviation, median) of values on a surface;
    non-finite values are ignored."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    keep = np.isfinite(values) & (weights > 0)
    if not keep.any():
        return float("nan"), float("nan"), float("nan")
    values, weights = values[keep], weights[keep]
    mean = float(np.average(values, weights=weights))
    sd = float(np.sqrt(np.average((values - mean) ** 2, weights=weights)))
    return mean, sd, float(np.median(values))


def mask_perimeter(mask, row_mm, col_mm, sigma=0.8):
    """Length (mm) of the outline of a 2D mask. The mask is smoothed a little and the outline taken
    at its 0.5 level (marching squares, sub-pixel), so the value does not jump with pixel staircases."""
    field = gaussian_filter(np.pad(np.asarray(mask, dtype=np.float64), 2), sigma)
    tl, tr, bl, br = field[:-1, :-1], field[:-1, 1:], field[1:, :-1], field[1:, 1:]
    rows, cols = np.mgrid[0:tl.shape[0], 0:tl.shape[1]].astype(np.float64)
    level = 0.5

    def cross(a, b):
        return (a >= level) != (b >= level)

    def frac(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(b != a, (level - a) / (b - a), 0.5)

    crossing = [cross(tl, tr), cross(tr, br), cross(bl, br), cross(tl, bl)]       # top, right, bottom, left
    points = [(rows, cols + frac(tl, tr)), (rows + frac(tr, br), cols + 1.0),
              (rows + 1.0, cols + frac(bl, br)), (rows + frac(tl, bl), cols)]
    count = sum(c.astype(int) for c in crossing)
    scale = np.array([row_mm, col_mm])

    def length(p, q):
        return np.hypot((p[0] - q[0]) * row_mm, (p[1] - q[1]) * col_mm)

    total = 0.0
    two = count == 2
    if two.any():
        first = np.full(tl.shape, -1); last = np.full(tl.shape, -1)
        for e in range(4):
            first = np.where(crossing[e] & (first < 0), e, first)
            last = np.where(crossing[e], e, last)
        for a in range(4):
            for b in range(a + 1, 4):
                sel = two & (first == a) & (last == b)
                if sel.any():
                    total += float(length((points[a][0][sel], points[a][1][sel]),
                                          (points[b][0][sel], points[b][1][sel])).sum())
    four = count == 4
    if four.any():
        centre_in = (tl + tr + bl + br) / 4.0 >= level
        for pairs, sel in ((((0, 3), (1, 2)), four & centre_in), (((0, 1), (2, 3)), four & ~centre_in)):
            for a, b in pairs:
                if sel.any():
                    total += float(length((points[a][0][sel], points[a][1][sel]),
                                          (points[b][0][sel], points[b][1][sel])).sum())
    return total


def mid_wall_mask(inner, outer, row_mm, col_mm):
    """The region inside the mid-thickness line of the wall in one 2D slice (bool). A point is on the
    mid-thickness line when it is as far from the cavity outline as from the outer outline: with signed
    distances (negative inside) d_in to the cavity and d_out to the outer outline, that is d_in + d_out = 0.
    Without a wall (outer = cavity) the line is the cavity outline itself."""
    inner = np.asarray(inner, dtype=bool)
    outer = np.asarray(outer, dtype=bool) | inner
    sampling = (float(row_mm), float(col_mm))
    d_in = distance_transform_edt(~inner, sampling=sampling) - distance_transform_edt(inner, sampling=sampling)
    d_out = distance_transform_edt(~outer, sampling=sampling) - distance_transform_edt(outer, sampling=sampling)
    return (d_in + d_out) <= 0.0


def mid_wall_perimeter(inner, outer, row_mm, col_mm):
    """Length (mm) of the mid-thickness line of the wall in one 2D slice."""
    return mask_perimeter(mid_wall_mask(inner, outer, row_mm, col_mm), row_mm, col_mm)


def outline_strain(lengths, ref_index, min_mm=5.0):
    """Circumferential strain from outline lengths. lengths: (frames, slices) in mm. Per frame the
    slices that have an outline both there and at ED are averaged, weighted by their ED length.
    Returns {'gl', 'eng', 'used'}: Green-Lagrange (the viewer's definition), engineering
    (L / L_ED - 1), and the number of slices behind each frame."""
    lengths = np.asarray(lengths, dtype=np.float64)
    reference = lengths[ref_index]
    gl, eng, used = [], [], []
    for row in lengths:
        ok = (reference >= min_mm) & (row >= min_mm)
        if not ok.any():
            gl.append(float("nan")); eng.append(float("nan")); used.append(0)
            continue
        ratio = row[ok] / reference[ok]
        weight = reference[ok]
        eng.append(float(np.average(ratio - 1.0, weights=weight)) * 100.0)
        gl.append(float(np.average(0.5 * (ratio ** 2 - 1.0), weights=weight)) * 100.0)
        used.append(int(ok.sum()))
    return {"gl": gl, "eng": eng, "used": used}


def thickness_strain(thickness, weights, ref_index, min_mm=1.0):
    """Radial strain (wall thickening) from the wall thickness in every slice. thickness, weights: (frames,
    slices); the weights are the wall areas. Per frame the slices with a wall both there and at ED are
    averaged, weighted by their ED wall area. Returns {'gl', 'eng', 'used'} like outline_strain."""
    thickness, weights = np.asarray(thickness, np.float64), np.asarray(weights, np.float64)
    reference, w_ref = thickness[ref_index], weights[ref_index]
    gl, eng, used = [], [], []
    for row in thickness:
        ok = (reference >= min_mm) & (row >= min_mm) & (w_ref > 0)
        if not ok.any():
            gl.append(float("nan")); eng.append(float("nan")); used.append(0)
            continue
        ratio, w = row[ok] / reference[ok], w_ref[ok]
        eng.append(float(np.average(ratio - 1.0, weights=w)) * 100.0)
        gl.append(float(np.average(0.5 * (ratio ** 2 - 1.0), weights=w)) * 100.0)
        used.append(int(ok.sum()))
    return {"gl": gl, "eng": eng, "used": used}


CURVE_COLOURS = {"A": "#2f6fe0", "B": "#f08c1e"}
BOTH_LV = "LV Cavity and LV Wall"


def curve_key(result, part):
    return f"{result}|{part}"


def curve_result(key):
    return key.split("|")[0]


class CurvePlot(QWidget):
    """Mean (or median) of a field over a surface against frame, one curve per result, with an
    optional +-1 SD band and a dashed marker at the frame shown. Drawn with QPainter."""

    def __init__(self):
        super().__init__()
        self.series = {}   # "A|LV Cavity" -> dict(frames, centre, sd)
        self.extra = {}    # result -> dict(frames, values): a second curve (dashed), e.g. from the outline
        self.cursors = {}  # result -> frame shown now
        self.names = {}
        self.band = True
        self.unit = ""
        self.title = ""
        self.setMinimumHeight(260)
        self.setMouseTracking(True)

    def set_data(self, series, names, unit, title, band, extra=None, extra_label=""):
        self.series, self.names, self.unit, self.title, self.band = series, names, unit, title, band
        self.two_parts = len({k.split("|")[1] for k in series if "|" in k}) > 1
        self.extra, self.extra_label = extra or {}, extra_label
        self.update()

    def set_cursors(self, cursors):
        self.cursors = cursors
        self.update()

    def _colour(self, key):
        """Colour of the result; the second surface of the same result (the wall) is a lighter tone."""
        colour = QColor(CURVE_COLOURS.get(curve_result(key), "#555555"))
        if getattr(self, "two_parts", False) and key.endswith("|LV Wall"):
            colour = colour.lighter(150)
        return colour

    def _rect(self):
        return QRectF(62, 24, max(self.width() - 62 - 16, 10), max(self.height() - 24 - 40, 10))

    def _ranges(self):
        frames = [f for s in self.series.values() for f in s["frames"]]
        lows, highs = [0.0], [0.0]
        for e in self.extra.values():
            values = np.asarray(e["values"], float)
            if np.isfinite(values).any():
                lows.append(float(np.nanmin(values))); highs.append(float(np.nanmax(values)))
        for s in self.series.values():
            centre, sd = np.asarray(s["centre"], float), np.asarray(s["sd"], float)
            spread = sd if self.band else np.zeros_like(sd)
            ok = np.isfinite(centre)
            if ok.any():
                lows.append(float(np.nanmin(centre[ok] - spread[ok])))
                highs.append(float(np.nanmax(centre[ok] + spread[ok])))
        if not frames:
            return (0.0, 1.0), (-1.0, 1.0)
        y0, y1 = min(lows), max(highs)
        if y1 - y0 < 1e-9:
            y0, y1 = y0 - 1.0, y1 + 1.0
        pad = 0.06 * (y1 - y0)
        x0, x1 = float(min(frames)), float(max(frames))
        return (x0, x1 if x1 > x0 else x0 + 1.0), (y0 - pad, y1 + pad)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        palette = self.palette()
        text_colour, grid_colour = palette.windowText().color(), QColor(160, 160, 160, 90)
        rect = self._rect()
        painter.setPen(text_colour)
        painter.drawText(QRectF(0, 2, self.width(), 18), Qt.AlignCenter, self.title)
        if not self.series:
            painter.drawText(rect, Qt.AlignCenter, "Press 'Draw curve' to calculate.")
            return
        (x0, x1), (y0, y1) = self._ranges()
        px = lambda x: rect.left() + (x - x0) / (x1 - x0) * rect.width()
        py = lambda y: rect.bottom() - (y - y0) / (y1 - y0) * rect.height()
        font = QFont(self.font()); font.setPointSizeF(max(font.pointSizeF() - 1, 7)); painter.setFont(font)
        steps = 5
        for i in range(steps + 1):
            y = y0 + (y1 - y0) * i / steps
            painter.setPen(QPen(grid_colour, 1)); painter.drawLine(QPointF(rect.left(), py(y)), QPointF(rect.right(), py(y)))
            painter.setPen(text_colour)
            painter.drawText(QRectF(0, py(y) - 8, rect.left() - 5, 16), Qt.AlignRight | Qt.AlignVCenter, f"{y:.1f}")
        frames = sorted({int(f) for s in self.series.values() for f in s["frames"]})
        stride = max(1, len(frames) // 10)
        for f in frames[::stride]:
            painter.setPen(text_colour)
            painter.drawText(QRectF(px(f) - 20, rect.bottom() + 3, 40, 14), Qt.AlignCenter, str(f + 1))
        painter.drawText(QRectF(rect.left(), rect.bottom() + 20, rect.width(), 16), Qt.AlignCenter, "Frame (cardiac phase)")
        painter.save(); painter.translate(12, rect.center().y()); painter.rotate(-90)
        painter.drawText(QRectF(-100, -8, 200, 16), Qt.AlignCenter, self.unit); painter.restore()
        painter.setPen(QPen(QColor(120, 120, 120), 1, Qt.DashLine))
        painter.drawLine(QPointF(rect.left(), py(0)), QPointF(rect.right(), py(0)))
        for result, s in self.series.items():
            colour = self._colour(result)
            square = getattr(self, "two_parts", False) and result.endswith("|LV Wall")
            f_, c_, d_ = np.asarray(s["frames"], float), np.asarray(s["centre"], float), np.asarray(s["sd"], float)
            ok = np.isfinite(c_)
            if self.band and ok.sum() > 1:
                polygon = QPolygonF([QPointF(px(a), py(b + d)) for a, b, d in zip(f_[ok], c_[ok], d_[ok])]
                                    + [QPointF(px(a), py(b - d)) for a, b, d in zip(f_[ok][::-1], c_[ok][::-1], d_[ok][::-1])])
                fill = QColor(colour); fill.setAlpha(45)
                painter.setPen(Qt.NoPen); painter.setBrush(fill); painter.drawPolygon(polygon); painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(colour, 2))
            previous = None
            for a, b in zip(f_[ok], c_[ok]):
                point = QPointF(px(a), py(b))
                if previous is not None:
                    painter.drawLine(previous, point)
                previous = point
            painter.setBrush(colour)
            for a, b in zip(f_[ok], c_[ok]):
                if square:
                    painter.drawRect(QRectF(px(a) - 2.2, py(b) - 2.2, 4.4, 4.4))
                else:
                    painter.drawEllipse(QPointF(px(a), py(b)), 2.2, 2.2)
            painter.setBrush(Qt.NoBrush)
            e = self.extra.get(result)
            if e is not None:
                painter.setPen(QPen(colour.darker(130), 2.5, Qt.DashLine))
                previous = None
                for a, b in zip(e["frames"], e["values"]):
                    if not np.isfinite(b):
                        previous = None
                        continue
                    point = QPointF(px(a), py(b))
                    if previous is not None:
                        painter.drawLine(previous, point)
                    previous = point
            cursor = self.cursors.get(result)
            if cursor is not None and x0 <= cursor <= x1:
                painter.setPen(QPen(colour, 1, Qt.DashLine))
                painter.drawLine(QPointF(px(cursor), rect.top()), QPointF(px(cursor), rect.bottom()))
        x = rect.left() + 8
        for result in self.series:
            painter.setPen(QPen(self._colour(result), 3))
            painter.drawLine(QPointF(x, rect.top() + 9), QPointF(x + 18, rect.top() + 9))
            painter.setPen(text_colour)
            label = self.names.get(result, result)
            painter.drawText(QRectF(x + 22, rect.top() + 1, 200, 16), Qt.AlignLeft | Qt.AlignVCenter, label)
            x += 30 + 7 * len(label)
        if self.extra:
            painter.setPen(QPen(QColor(90, 90, 90), 2.5, Qt.DashLine))
            painter.drawLine(QPointF(x, rect.top() + 9), QPointF(x + 18, rect.top() + 9))
            painter.setPen(text_colour)
            painter.drawText(QRectF(x + 22, rect.top() + 1, 300, 16), Qt.AlignLeft | Qt.AlignVCenter, self.extra_label)

    def mouseMoveEvent(self, event):
        if not self.series:
            return
        rect = self._rect()
        (x0, x1), (y0, y1) = self._ranges()
        best, text = 12.0, None
        for result, s in self.series.items():
            for f, c, d in zip(s["frames"], s["centre"], s["sd"]):
                if not np.isfinite(c):
                    continue
                dx = rect.left() + (f - x0) / (x1 - x0) * rect.width() - event.x()
                dy = rect.bottom() - (c - y0) / (y1 - y0) * rect.height() - event.y()
                if (dx * dx + dy * dy) ** 0.5 < best:
                    best = (dx * dx + dy * dy) ** 0.5
                    text = f"{self.names.get(result, result)}, frame {int(f) + 1}: {c:.2f} {self.unit.split('(')[-1].rstrip(')')}  (SD {d:.2f})"
        for result, e in self.extra.items():
            for f, c in zip(e["frames"], e["values"]):
                if not np.isfinite(c):
                    continue
                dx = rect.left() + (f - x0) / (x1 - x0) * rect.width() - event.x()
                dy = rect.bottom() - (c - y0) / (y1 - y0) * rect.height() - event.y()
                if (dx * dx + dy * dy) ** 0.5 < best:
                    best = (dx * dx + dy * dy) ** 0.5
                    text = f"{self.names.get(result, result)}, frame {int(f) + 1}, {self.extra_label}: {c:.2f} %"
        if text:
            QToolTip.showText(event.globalPos(), text, self)


class SurfaceCurveDialog(QDialog):
    """Average of a field (strain, displacement) over a whole surface, frame by frame."""

    def __init__(self, viewer):
        super().__init__(viewer)
        self.viewer = viewer
        self.setWindowTitle("Strain and displacement curves")
        self.setModal(False)
        self.resize(760, 560)
        layout = QVBoxLayout(self)
        form = QGridLayout()
        self.field_combo = QComboBox()
        for name in list(STRAIN_KEYS) + list(DISPLACEMENT_KEYS) + list(COMPONENT_KEYS):
            self.field_combo.addItem(name)
        self.field_combo.setCurrentText("Circumferential strain")
        self.field_combo.setToolTip(
            "The quantity to average over the surface. Strain is Green-Lagrange strain relative to "
            "the end-diastolic (ED) frame, in %, so it is 0 at ED; negative means shortening. "
            "Displacement is the movement of the surface points from their ED position, in mm. The radial, "
            "long-axis and twist versions split it along the cavity axis: radial is the wall moving "
            "in (negative) or out, which is what circumferential strain depends on. 'Radial displacement as % of "
            "the ED radius' is the change of circumference the field implies at the wall: compare it with "
            "the dashed outline curve (engineering).")
        self.part_combo = QComboBox()
        self.part_combo.setToolTip("Which surface to average over. 'LV Cavity' is the inner (endocardial) "
                                   "surface; 'LV Wall' is the myocardium surface (inner and outer). "
                                   "'LV Cavity and LV Wall' draws both (the wall in a lighter tone). "
                                   "Circumferential strain and radial strain (thickening) are strains of the wall, "
                                   "so only 'LV Wall' is offered for them.")
        self._last_ticked = None
        self.stat_combo = QComboBox()
        self.stat_combo.addItem("Mean (weighted by surface area)", "mean")
        self.stat_combo.addItem("Median (ignores outliers)", "median")
        self.stat_combo.setToolTip("The median is not pulled by a few noisy patches, so comparing it with "
                                   "the mean shows how much of the average is noise.")
        self.band_check = QCheckBox("Show spread (+-1 SD over the surface)")
        self.band_check.setChecked(True)
        self.band_check.stateChanged.connect(lambda *_: self.redraw())
        self.stat_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.field_combo.currentIndexChanged.connect(lambda *_: self.draw())
        self.part_combo.currentIndexChanged.connect(lambda *_: self.draw())
        form.addWidget(QLabel("Quantity"), 0, 0); form.addWidget(self.field_combo, 0, 1)
        form.addWidget(QLabel("Surface"), 0, 2); form.addWidget(self.part_combo, 0, 3)
        form.addWidget(QLabel("Average"), 1, 0); form.addWidget(self.stat_combo, 1, 1)
        form.addWidget(self.band_check, 1, 2, 1, 2)
        self.outline_check = QCheckBox("Outline based circumferential strain")
        self.outline_check.setChecked(True)
        self.outline_check.setToolTip(
            "Circumferential strain taken from your segmentation alone: the length of the cavity outline "
            "in every slice, compared with its length at ED, averaged over the slices (weighted by ED "
            "length). It needs no registration, so it shows what the registration should reach. "
            "Only for circumferential strain, and only on the cavity.")
        self.outline_check.stateChanged.connect(lambda *_: self.draw())
        self.outline_def = QComboBox()
        self.outline_def.addItem("Green-Lagrange (the viewer's strain)", "gl")
        self.outline_def.addItem("Engineering (change in length)", "eng")
        self.outline_def.setToolTip("Which definition of strain, for the surface curve and the dashed outline "
                                    "curve alike. Green-Lagrange = (L^2 / L_ED^2 - 1) / 2, the definition the "
                                    "viewer's maps use. Engineering = L / L_ED - 1, the one most papers quote; "
                                    "it is deeper. (Volumetric strain and displacements are not affected.)")
        self._outline_tip = self.outline_check.toolTip()
        self._definition_tip = self.outline_def.toolTip()
        self.outline_def.currentIndexChanged.connect(lambda *_: self.redraw())
        form.addWidget(self.outline_check, 2, 0, 1, 2)
        form.addWidget(self.outline_def, 2, 2, 1, 2)
        self.caps_check = QCheckBox("Leave out the flat ends of the surface (cut by the first and last slice)")
        self.caps_check.setChecked(True)
        self.caps_check.setToolTip(
            "The surface of a segmented cavity is closed at the first and last slice by flat caps. Radial "
            "and circumferential strain mean nothing there, and they would dominate the average. Ticked: "
            "only the side wall is averaged.")
        self.caps_check.stateChanged.connect(lambda *_: self.draw())
        form.addWidget(self.caps_check, 3, 0, 1, 4)
        self.trim_spin = QSpinBox()
        self.trim_spin.setRange(0, 3)
        self.trim_spin.setToolTip(
            "Also leave out whole slices at the first and the last slice of the surface. The first and last slice "
            "of a stack are where the segmentation is least reliable (the wall may be partly cut or the outline "
            "may jump between phases); 0 keeps them.")
        self.trim_spin.valueChanged.connect(lambda *_: self.draw())
        form.addWidget(QLabel("Also leave out slices at each end"), 4, 0, 1, 2)
        form.addWidget(self.trim_spin, 4, 2)
        layout.addLayout(form)
        self.plot = CurvePlot()
        layout.addWidget(self.plot, 1)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        row = QHBoxLayout()
        self.draw_button = QPushButton("Draw curve")
        self.draw_button.clicked.connect(lambda *_: self.draw())
        self.csv_button = QPushButton("Save values as CSV")
        self.csv_button.clicked.connect(lambda *_: self.save_csv())
        row.addWidget(self.draw_button); row.addWidget(self.csv_button); row.addStretch()
        layout.addLayout(row)
        self.data, self.outline = {}, {}

    WALL_ONLY_FIELDS = ("Circumferential strain", RADIAL_STRAIN_NAME)

    def sync_parts(self):
        """Offer the surfaces that exist in the shown results. Circumferential strain and radial strain
        (thickening) are strains of the wall, so for results with a wall only 'LV Wall' is offered for them.
        Returns True when the list changed."""
        parts = [p for p in ("LV Cavity", "LV Wall") if p in self.viewer.available_parts(
            self.viewer.phases[self.viewer.phase_slider.value()] if self.viewer.phases else None)]
        field = self.field_combo.currentText() if hasattr(self, "field_combo") else ""
        if field in self.WALL_ONLY_FIELDS and "LV Wall" in parts:
            wanted = ["LV Wall"]
        else:
            wanted = list(parts or ["LV Cavity", "LV Wall"])
            if len(parts) == 2:
                wanted.append(BOTH_LV)
        shown = [self.part_combo.itemText(i) for i in range(self.part_combo.count())]
        if shown == wanted:
            return False
        current = self.part_combo.currentText()
        self.part_combo.blockSignals(True)
        self.part_combo.clear()
        self.part_combo.addItems(wanted)
        self.part_combo.setCurrentText(current if current in wanted else wanted[0])
        self.part_combo.blockSignals(False)
        self.data = {}
        return True

    def prepare(self):
        """Offer the surfaces that exist in the shown results."""
        self.sync_parts()
        self.follow_surface(force=True)
        self.update_controls()
        if self.viewer.set_choices(self.field_combo, self.viewer.quantity_reasons(), prefer="Circumferential strain"):
            self.data = {}                        # the quantity changed: draw it again

    def follow_surface(self, force=False):
        """Average over what is shown in the 3D view: both LV surfaces when both are ticked, otherwise the
        ticked one. It is set when the dialog opens and when the ticks change, so a choice made by hand
        stays while the ticks stay the same. Returns True when the choice changed."""
        ticked = tuple(p for p in self.viewer.selected_surfaces() if p.startswith("LV"))
        if ticked == self._last_ticked and not force:
            return False
        self._last_ticked = ticked
        names = [self.part_combo.itemText(i) for i in range(self.part_combo.count())]
        if len(ticked) == 2 and BOTH_LV in names:
            wanted = BOTH_LV
        else:
            usable = [p for p in ticked if p in names]
            if not usable:
                return False
            wanted = usable[0]
        if self.part_combo.currentText() == wanted:
            return False
        self.part_combo.blockSignals(True)
        self.part_combo.setCurrentText(wanted)
        self.part_combo.blockSignals(False)
        self.data = {}                            # draw it again for the new surface
        return True

    OUTLINE_FIELDS = ("Circumferential strain", RADIAL_PCT_NAME, RADIAL_STRAIN_NAME)
    OUTLINE_TIP = ("The dashed curve exists for circumferential strain and the radial displacement as % of the "
                   "ED radius (from the mid-thickness line of the wall: half way between the cavity and the "
                   "outer outline) and for radial strain (wall thickening = wall area divided by the length of "
                   "that mid-thickness line, results with a wall only): the quantities the outlines "
                   "give without registration.")
    DEFINITION_TIP = ("Green-Lagrange or engineering strain applies to the strain quantities (not to volumetric "
                      "strain, and not to displacements).")

    def update_controls(self):
        """Enable only the options that mean something for the chosen quantity."""
        field = self.field_combo.currentText()
        key = FIELD_KEYS.get(field, "")
        outline_ok = field in ("Circumferential strain", RADIAL_PCT_NAME) or (
            field == RADIAL_STRAIN_NAME and any(self.viewer.has_wall(r) for r in self.viewer.active_results()))
        self.outline_check.setText("Outline based radial strain (i.e. thickening)" if field == RADIAL_STRAIN_NAME else
                                   "Outline based radial displacement" if field == RADIAL_PCT_NAME else
                                   "Outline based circumferential strain")
        definition_ok = key in STRAIN_KEYS.values() and key != "Strain_Volumetric_pct"
        self.outline_check.setEnabled(outline_ok)
        self.outline_check.setToolTip(self._outline_tip if outline_ok else
                                      f"Not available for '{field}'. " + self.OUTLINE_TIP)
        self.outline_def.setEnabled(definition_ok)
        self.outline_def.setToolTip(self._definition_tip if definition_ok else
                                    f"Not used for '{field}'. " + self.DEFINITION_TIP)

    def chosen_parts(self):
        text = self.part_combo.currentText()
        return ["LV Cavity", "LV Wall"] if text == BOTH_LV else [text]

    def draw(self):
        viewer = self.viewer
        self.sync_parts()
        self.update_controls()
        field = self.field_combo.currentText()
        key = {**STRAIN_KEYS, **DISPLACEMENT_KEYS, **COMPONENT_KEYS}[field]
        self.data, self.outline, notes = {}, {}, []
        parts = self.chosen_parts()
        for result in viewer.active_results():
            for part in parts:
                label = slot_name(viewer.ctx, result) + (f" ({part})" if len(parts) > 1 else "")
                try:
                    self.data[curve_key(result, part)] = viewer.surface_curve(
                        result, part, key, exclude_caps=self.caps_check.isChecked(),
                        **({"trim_slices": self.trim_spin.value()} if self.trim_spin.value() else {}))
                    if self.caps_check.isChecked():
                        d = self.data[curve_key(result, part)]
                        notes.append(f"{label}: {d.get('area_left_out_pct', 0.0):.1f} % of the surface area "
                                     "(the flat ends) left out.")
                except Cancelled:
                    self.note.setText("Cancelled.")
                    return
                except Exception as error:  # noqa: BLE001
                    notes.append(f"{label}: {error}")
        if self.outline_check.isChecked() and field in self.OUTLINE_FIELDS:
            for result in viewer.active_results():
                try:
                    if field == RADIAL_STRAIN_NAME:
                        if not viewer.has_wall(result):
                            notes.append(f"{slot_name(viewer.ctx, result)}: no wall, so no thickness curve.")
                            continue
                        self.outline[result] = viewer.wall_curve(result)
                        what = "wall thickness"
                    else:
                        self.outline[result] = viewer.outline_curve(result)
                        what = "mid-thickness outline"
                    used = self.outline[result]["used"]
                    notes.append(f"{slot_name(viewer.ctx, result)} {what}: {min(used[1:] or used)} to {max(used)} "
                                 "slices per frame.")
                except Exception as error:  # noqa: BLE001
                    notes.append(f"{slot_name(viewer.ctx, result)} outline strain: {error}")
        self.note.setText("\n".join(notes) if notes else
                          "Each point is the average over the whole surface, taken on the ED surface "
                          "(the same material points in every frame). Strain is 0 at ED. Hover a point for "
                          "its value.")
        self.redraw()

    def redraw(self):
        field, part = self.field_combo.currentText(), self.part_combo.currentText()
        parts = self.chosen_parts()
        stat = self.stat_combo.currentData()
        unit = "%" if (field in STRAIN_KEYS or field == RADIAL_PCT_NAME) else "mm"
        engineering = self.outline_def.currentData() == "eng"
        sfx = "_eng" if engineering else ""
        series = {r: {"frames": d["frames"], "centre": d[stat + (sfx if stat + "_eng" in d else "")],
                      "sd": d["sd" + (sfx if "sd_eng" in d else "")]} for r, d in self.data.items()}
        names = {k: slot_name(self.viewer.ctx, curve_result(k)) + (f" ({k.split('|')[1]})" if len(parts) > 1 else "")
                 for k in self.data}
        word = "Mean" if stat == "mean" else "Median"
        kind = "eng" if field == RADIAL_PCT_NAME else self.outline_def.currentData()   # u_r / r is a change of length
        extra = {}          # the outline curve belongs to the cavity series (or to the first one of its result)
        for r, o in getattr(self, "outline", {}).items():
            keys = [k for k in self.data if curve_result(k) == r]
            if keys and field in self.OUTLINE_FIELDS:
                target = curve_key(r, "LV Cavity") if curve_key(r, "LV Cavity") in keys else keys[0]
                extra[target] = {"frames": o["frames"], "values": o[kind]}
        label = ("outline based radial strain (i.e. thickening), " if field == RADIAL_STRAIN_NAME else "outline based radial displacement, " if field == RADIAL_PCT_NAME else "outline based circumferential strain, ") + \
            ("Green-Lagrange" if kind == "gl" else "engineering")
        self.plot.set_data(series, names, f"{field} ({unit})", f"{word} {field.lower()} over the " + (f"{part} surface" if len(parts) == 1 else "LV Cavity and LV Wall surfaces"),
                           self.band_check.isChecked(), extra, label)
        self.viewer.update_curve_cursors()

    def save_csv(self):
        if not self.data:
            QMessageBox.information(self, APP_NAME, "Draw a curve first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save values", "surface_curve.csv", "CSV (*.csv)")
        if not path:
            return
        field, part = self.field_combo.currentText(), self.part_combo.currentText()
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            sfx = "_eng" if self.outline_def.currentData() == "eng" else ""
            writer.writerow(["patient", "surface", "quantity", "definition", "frame", "mean", "median", "sd"])
            for curve, d in self.data.items():
                result, part = curve_result(curve), curve.split("|")[1]
                eng = sfx and "mean_eng" in d
                name = "engineering" if eng else ("Green-Lagrange" if field in STRAIN_KEYS else "")
                for i, frame in enumerate(d["frames"]):
                    pick = (lambda k: d[k + "_eng"][i] if eng else d[k][i])
                    writer.writerow([slot_name(self.viewer.ctx, result), part, field, name, frame,
                                     pick("mean"), pick("median"), pick("sd")])


class ViewerTab(QWidget):

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.plotter = None
        self.phases = []
        self.phases_by_result = {key: [] for key in RESULT_KEYS}
        self.references = {}
        self.current_meshes = {}
        self.current_parts = {}
        self.surface_actors = {}
        self.first_render = True
        self.playing = False
        self._initialised = False
        self._plotter_failed = False
        self._last_error = ""
        self.matcher = PhaseMatcher(ctx)
        self.volume_cache = {}  # result -> cavity volume of every phase (for the ejection-fraction plot)
        self.phase_cache = OrderedDict()
        self.disp_cache = OrderedDict()
        self.strain_cache = OrderedDict()
        self.bounds_cache = {}  # result -> box around the heart over all phases (fixed axis grid)
        self.curve_cache = {}  # (result, surface, field, ...) -> averages per frame
        self.mesh_cache = OrderedDict()  # finished surfaces, so scrubbing back over seen phases is quick
        self.align_cache = {}  # result -> slice_alignment() of its ED frame

        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.advance_phase)
        self.render_timer = QTimer(self)  # while dragging the slider: draw at most every 25 ms, newest frame
        self.render_timer.setSingleShot(True)
        self.render_timer.setInterval(25)
        self.render_timer.timeout.connect(lambda: self.render())
        self.prefetch_timer = QTimer(self)  # builds the frames that are not ready yet while nothing else happens
        self.prefetch_timer.setSingleShot(True)
        self.prefetch_timer.timeout.connect(self.prefetch_step)
        self._prefetch_skip = set()

        outer = QHBoxLayout(self)
        if VIEWER_IMPORT_ERROR is not None:
            message = QLabel(
                "The 3D viewer needs pyvista, pyvistaqt and scikit-image.\n\n"
                "pip install pyvista pyvistaqt scikit-image\n\n"
                f"Import error: {VIEWER_IMPORT_ERROR}")
            message.setWordWrap(True)
            outer.addWidget(message)
            return

        self.init_ui(outer)
        self.update_mode_labels()
        ctx.grid_changed.connect(self.update_mode_labels)
        ctx.grid_changed.connect(self.refresh)

    # --------------------------------------------------------
    # UI
    # --------------------------------------------------------

    def init_ui(self, outer):
        group = QGroupBox("Reconstruction Controls")
        group.setObjectName("orangeBox")  # orange like the other tabs (see APP_STYLE in Main)
        group.setProperty("taskBox", True)  # bold title, normal rows
        layout = QVBoxLayout(group)
        layout.setSpacing(4)
        group2 = QGroupBox("Display Options")  # second orange box
        group2.setObjectName("orangeBox")
        group2.setProperty("taskBox", True)
        display = QVBoxLayout(group2)
        display.setSpacing(4)
        group3 = QGroupBox("Export Options")  # third orange box
        group3.setObjectName("orangeBox")
        group3.setProperty("taskBox", True)
        export = QVBoxLayout(group3)
        export.setSpacing(4)

        def row(text, widget, tip=""):
            """Label on the left, small control on the right (saves a line per setting)."""
            line = QHBoxLayout()
            label = QLabel(text)
            if tip:
                label.setToolTip(tip)
                widget.setToolTip(tip)
            line.addWidget(label, 1)
            widget.setMaximumWidth(100)
            line.addWidget(widget)
            layout.addLayout(line)
            return label

        def combo(items, label):
            layout.addWidget(QLabel(label))
            box = QComboBox()
            box.addItems(items)
            box.currentIndexChanged.connect(lambda *_: self.render())
            layout.addWidget(box)
            return box

        layout.addWidget(QLabel("Segmentation result:"))
        self.result_combo = RichComboBox()  # the words 'overlaid' / 'side by side' are bold dark red
        self.result_combo.addItems([label for label, _ in RESULT_MODES])
        self.result_mode_labels = [label for label, _ in RESULT_MODES]
        self.result_combo.setToolTip(
            "Result A and B are set on the Setup tab and filled by Segment. The two-result modes "
            "show both in one scene so the models can be compared directly.")
        self.result_combo.currentIndexChanged.connect(self.result_mode_changed)
        layout.addWidget(self.result_combo)
        layout.addWidget(QLabel("Surfaces to display:"))
        self.surface_checks = {}
        surface_grid = QGridLayout()
        layout.addLayout(surface_grid)
        for position, part in enumerate(SURFACE_PARTS):
            box = QCheckBox(part)
            box.setChecked(part == "LV Wall")
            box.setToolTip(f"Show the {part} surface. Any combination can be on; "
                           f"colour: {PART_COLOUR_NAMES[part]}.")
            box.stateChanged.connect(lambda *_: self.render())
            self.surface_checks[part] = box
            surface_grid.addWidget(box, position // 2, position % 2)
        self.geometry_source_combo = combo(
            ["Actual selected phase", "ED reference", "Displacement-deformed ED"],
            "Geometry source:")
        self.colouring_combo = combo(
            ["Uniform", DISTANCE_KEY, *DISPLACEMENT_KEYS.keys(), *STRAIN_KEYS.keys()],
            "Surface colouring:")

        self.deformation_scale_spin = QDoubleSpinBox()
        self.deformation_scale_spin.setRange(0.0, 5.0)
        self.deformation_scale_spin.setSingleStep(0.1)
        self.deformation_scale_spin.setDecimals(2)
        self.deformation_scale_spin.setValue(1.0)
        self.deformation_scale_spin.setSuffix(" x")
        self.deformation_scale_spin.valueChanged.connect(lambda *_: self.render())
        row("Deformation scale (deformed ED):", self.deformation_scale_spin,
            "1.0 applies the calculated physical displacement; larger values exaggerate motion. "
            "Only used with the geometry source 'Displacement-deformed ED'.")

        self.match_title = QLabel("Match phases by:")
        display.addWidget(self.match_title)
        self.match_combo = QComboBox()
        for key, label in PHASE_MATCH_MODES:
            self.match_combo.addItem(label, key)
        self.match_combo.setToolTip(
            "Used when two results are shown: the slider follows slot A and slot B shows the "
            "matching phase. ED/ES landmarks line up end diastole and end systole (largest and "
            "smallest LV cavity), so different heart rates still match; trigger time matches by "
            "time in the cycle; phase number pairs identical phase numbers.\n"
            "Greyed out when only one result is shown.")
        self.match_combo.currentIndexChanged.connect(lambda *_: self.render())
        display.addWidget(self.match_combo)

        display.addWidget(QLabel("Cardiac phase:"))
        self.phase_label = QLabel("-")
        display.addWidget(self.phase_label)
        self.phase_slider = QSlider(Qt.Horizontal)
        self.phase_slider.setTickPosition(QSlider.TicksBelow)
        self.phase_slider.valueChanged.connect(self.phase_slider_changed)
        display.addWidget(self.phase_slider)

        self.sdf_spin = QDoubleSpinBox()
        self.sdf_spin.setRange(0.0, 3.0)
        self.sdf_spin.setSingleStep(0.1)
        self.sdf_spin.setDecimals(2)
        self.sdf_spin.setValue(DEFAULT_SDF_SMOOTHING_MM)
        row("SDF Gaussian smoothing (mm):", self.sdf_spin, "Gaussian smoothing of the signed distance field the surface is made from.")

        self.iteration_spin = QSpinBox()
        self.iteration_spin.setRange(0, 100)
        self.iteration_spin.setValue(DEFAULT_MESH_ITERATIONS)
        row("Extra mesh smoothing steps:", self.iteration_spin, "Additional mesh smoothing iterations.")

        self.relax_spin = QDoubleSpinBox()
        self.relax_spin.setRange(0.001, 0.2)
        self.relax_spin.setDecimals(3)
        self.relax_spin.setSingleStep(0.005)
        self.relax_spin.setValue(DEFAULT_RELAXATION)
        row("Mesh relaxation factor:", self.relax_spin, "How far each smoothing step moves the vertices.")

        self.close_ends_check = QCheckBox("Close open ends (flat caps)")
        self.close_ends_check.setChecked(True)
        self.close_ends_check.setToolTip(
            "A mask that reaches the first or last slice leaves the mesh open there. Ticked: add a "
            "flat cap half a slice beyond that slice. The cap is artificial, so colours and strain "
            "next to it are less reliable. Unticked: show the surface exactly as segmented.")
        self.close_ends_check.stateChanged.connect(lambda *_: self.render())
        layout.addWidget(self.close_ends_check)

        self.align_check = QCheckBox("Align the slices (removes breath-hold offsets)")
        self.align_check.setChecked(True)
        self.align_check.setToolTip(
            "Every short-axis slice is a separate breath-hold, so the heart sits a little differently in each "
            "slice and the surface shows steps. Ticked: a smooth, gently curved line (the long axis) is fitted through the "
            "cavity centres of the end-diastolic frame and every slice is moved in its plane onto that line. The "
            "same move is used in all frames, so the real movement of the heart is kept. Only the picture changes: "
            "your segmentation, the displacement and all numbers stay as they are.")
        self.align_check.stateChanged.connect(lambda *_: self.render())
        layout.addWidget(self.align_check)

        gap_row = QHBoxLayout()
        gap_row.addWidget(QLabel("Fill gaps between slices (slices):"))
        self.gap_spin = QSpinBox()
        self.gap_spin.setRange(0, 4)
        self.gap_spin.setValue(2)
        self.gap_spin.setToolTip(
            "A slice where the wall was missed or drawn thin leaves a slit in the surface. A hole of up to this many "
            "slices, with wall in the slices on both sides, is filled before the surface is built. 0 = off. Only the "
            "picture changes; your segmentation stays as it is.")
        self.gap_spin.valueChanged.connect(lambda *_: self.render())
        gap_row.addWidget(self.gap_spin)
        gap_row.addStretch(1)
        layout.addLayout(gap_row)


        def button(text, slot, box=None):
            b = QPushButton(text)
            b.clicked.connect(lambda *_: slot())
            (layout if box is None else box).addWidget(b)  # not "box or layout": an empty layout counts as False
            return b

        self.update_button = button("Update reconstruction", self.render)
        button("Reload data from disk", self.refresh)
        self.export_button = button("Export current mesh", self.export_mesh, export)
        self.play_button = button("Play cardiac cycle", self.toggle_playback, display)
        self.prefetch_check = QCheckBox("Prepare all frames while idle")
        self.prefetch_check.setChecked(True)
        self.prefetch_check.setToolTip(
            "When nothing is happening, the surfaces of the other frames are built one after the other, "
            "so that scrolling or playing over them is instant. It stops the moment you move the slider "
            "or change a setting. Uses some memory (a few MB per frame). The right ventricle is not "
            "prepared ahead.")
        self.prefetch_check.stateChanged.connect(
            lambda *_: self.schedule_prefetch() if self.prefetch_check.isChecked() else self.prefetch_timer.stop())
        display.addWidget(self.prefetch_check)
        self.prefetch_label = QLabel("")
        self.prefetch_label.setStyleSheet("color: #777777;")
        self.prefetch_label.setWordWrap(True)
        self.prefetch_label.setVisible(False)          # shown only while it has something to say
        display.addWidget(self.prefetch_label)
        camera_row = QHBoxLayout()
        display.addLayout(camera_row)
        button("Reset camera", self.reset_camera, camera_row)
        button("Colour scale options", self.edit_colour_scale, camera_row)  # or double-click the colour bar

        fps_row = QHBoxLayout()
        fps_row.addWidget(QLabel("Video frame rate (FPS):"), 1)
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(15)
        self.fps_spin.setMaximumWidth(100)
        fps_row.addWidget(self.fps_spin)
        export.addLayout(fps_row)
        self.video_export_button = button("Export cardiac cycle as MP4", self.export_video, export)
        button("View saved video", self.view_saved_video, export)

        self.info_label = QLabel("Open this tab after segmenting (and computing displacement).")
        self.info_label.setWordWrap(True)

        panel = QWidget()  # both orange boxes, one above the other
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(group)
        panel_layout.addWidget(group2)
        panel_layout.addWidget(group3)
        panel_layout.addStretch()

        scroll = QScrollArea()
        self.control_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        try:
            wide = max(330, int(panel.minimumSizeHint().width() + 2 * scroll.frameWidth() + 24))   # no sideways scrolling
        except Exception:
            wide = 330
        scroll.setMinimumWidth(wide)
        scroll.setMaximumWidth(max(380, wide + 40))
        outer.addWidget(scroll, 1)

        # The OpenGL/VTK widget is created lazily, only when this tab is first shown,
        # so a graphics-driver problem cannot blank the whole application at start-up.
        self.plot_area = QVBoxLayout()
        self.plot_placeholder = QLabel("Opening 3D view...")
        self.plot_placeholder.setAlignment(Qt.AlignCenter)
        self.plot_placeholder.setWordWrap(True)
        self.plot_area.addWidget(self.plot_placeholder)
        self.legend_bar = LegendBar()  # colour key: a fixed strip above the ejection-fraction plot
        self.plot_area.addWidget(self.legend_bar)
        self.info_box = QGroupBox("Information")  # the changing numbers, as boxes (like the 2D Viewer)
        self.info_box.setObjectName("orangeBox")
        self.info_box.setProperty("taskBox", True)
        info_layout = QVBoxLayout(self.info_box)
        self.info_table = QGridLayout()
        self.info_table.setHorizontalSpacing(4)
        self.info_table.setVerticalSpacing(3)
        info_layout.addLayout(self.info_table)
        self.info_box.setVisible(False)
        self.info_rows, self.distance_rows = [], []
        self.bar_geometry = {}  # where the user dragged the colour bar: position_x/_y, width, height
        self.scale_overrides = {}  # colouring -> {'clim': (low, high)}, set by double click
        self.ef_panel = QWidget()
        ef_layout = QVBoxLayout(self.ef_panel)
        ef_layout.setContentsMargins(0, 0, 0, 0)
        head_row = QHBoxLayout()
        head = QLabel("Ejection fraction  (click or drag in the plot, or use the slider)")
        head.setStyleSheet("font-weight: bold;")
        head_row.addWidget(head, 1)
        head_row.addWidget(QLabel("x-axis:"))
        self.ef_axis_combo = QComboBox()
        self.ef_axis_combo.addItem("Frame number", "frame")
        self.ef_axis_combo.addItem("Cardiac cycle position (ED = 0, ES = 1)", "cycle")
        self.ef_axis_combo.setToolTip(
            "Cardiac cycle position lines up end diastole and end systole of both results, so two "
            "patients with different heart rates or frame counts can be compared curve to curve.")
        self.ef_axis_combo.currentIndexChanged.connect(lambda *_: self.update_ef_plot(
            self.active_results(), {r: self._phase_of(r, self.current_phase) for r in self.active_results()})
            if self.phases else None)
        head_row.addWidget(self.ef_axis_combo)
        ef_layout.addLayout(head_row)
        self.ef_plot = EfPlot()
        self.ef_plot.frame_picked.connect(self.ef_frame_picked)
        ef_layout.addWidget(self.ef_plot)
        row = QHBoxLayout()
        row.addWidget(QLabel("Frame"))
        self.ef_slider = QSlider(Qt.Horizontal)
        self.ef_slider.setTickPosition(QSlider.TicksBelow)
        self.ef_slider.valueChanged.connect(self.ef_slider_changed)
        row.addWidget(self.ef_slider, 1)
        ef_layout.addLayout(row)
        self.ef_label = QLabel("")
        self.ef_label.setWordWrap(True)
        ef_layout.addWidget(self.ef_label)
        self.kpi_dialog = KpiDialog(self, self.ef_panel)  # the plot now lives in this window
        # Below the 3D view: Information and the ejection-fraction plot in a scroll area, with a
        # draggable splitter so the 3D view can be made bigger.
        lower = QWidget()
        lower_layout = QVBoxLayout(lower)
        lower_layout.setContentsMargins(0, 0, 0, 0)
        lower_layout.addWidget(self.info_box)
        self.kpi_button = QPushButton("Heart KPI Summary")
        self.kpi_button.clicked.connect(lambda *_: self.open_kpi_summary())
        lower_layout.addWidget(self.kpi_button)
        self.curve_button = QPushButton("Strain and displacement curves")
        self.curve_button.setToolTip("Average of a field (circumferential, radial or longitudinal strain, "
                                     "displacement ...) over the whole surface, frame by frame.")
        self.curve_button.clicked.connect(lambda *_: self.open_curve_dialog())
        lower_layout.addWidget(self.curve_button)
        lower_layout.addWidget(self.info_label)      # the settings in words: next to the numbers, not in the control panel
        lower_layout.addStretch()
        self.lower_scroll = QScrollArea()
        self.lower_scroll.setWidgetResizable(True)
        self.lower_scroll.setFrameShape(QScrollArea.NoFrame)
        self.lower_scroll.setWidget(lower)
        top = QWidget()
        top.setLayout(self.plot_area)
        self.plot_area.setContentsMargins(0, 0, 0, 0)
        self.right_split = QSplitter(Qt.Vertical)
        self.right_split.addWidget(top)
        self.right_split.addWidget(self.lower_scroll)
        self.right_split.setStretchFactor(0, 3)
        self.right_split.setStretchFactor(1, 1)
        self.right_split.setSizes([700, 250])
        outer.addWidget(self.right_split, 4)

    def update_mode_labels(self):
        """Show the slot names (Setup tab) in the display-mode list."""
        a, b = slot_name(self.ctx, "A"), slot_name(self.ctx, "B")
        labels = (a, b, f"{a} and {b} side by side", f"{a} and {b} overlaid")
        for index, text in enumerate(labels):
            self.result_combo.setItemText(index, text)
        rich = (name_html(a), name_html(b), f"{name_html(a)} and {name_html(b)} side by side",
                f"{name_html(a)} and {name_html(b)} overlaid")  # names: bold dark red
        for index, html in enumerate(rich):
            self.result_combo.setItemData(index, html, RICH_ROLE)

    def fit_window_to_panel(self):
        """Make the window tall enough for the whole left control panel (as far as the screen allows), so
        nothing has to be scrolled to. Done once, when the tab is first shown; not for a maximised window."""
        try:
            window, scroll = self.window(), self.control_scroll
            if window.isMaximized() or window.isFullScreen():
                return
            wide = scroll.widget().minimumSizeHint().width() + 2 * scroll.frameWidth() + 24
            if wide > scroll.minimumWidth():          # the panel is wider than its frame: widen the frame
                scroll.setMinimumWidth(wide)
                scroll.setMaximumWidth(max(scroll.maximumWidth(), wide + 40))
            need = scroll.widget().sizeHint().height() + 2 * scroll.frameWidth()
            missing = need - scroll.viewport().height()
            if missing <= 0:
                return
            screen = QApplication.primaryScreen()
            area = screen.availableGeometry() if screen is not None else None
            height = window.height() + missing + 4
            if area is not None:
                height = min(height, area.height())
            if height > window.height():
                window.resize(window.width(), height)
                if area is not None and window.y() + height > area.bottom():   # keep the bottom on the screen
                    window.move(window.x(), max(area.top(), area.bottom() - height))
        except Exception:  # noqa: BLE001 - only a convenience
            pass

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_fitted", False):
            self._fitted = True
            QTimer.singleShot(300, self.fit_window_to_panel)    # after the layout has settled
        if (VIEWER_IMPORT_ERROR is None and not self._initialised
                and not self._plotter_failed):
            QTimer.singleShot(50, self.create_plotter)  # let the tab paint first

    def create_plotter(self):
        if self.plotter is not None or self._plotter_failed:
            return
        try:
            print("Creating 3D view...", flush=True)
            plotter = QtInteractor(self)
            plotter.set_background("white")
            plotter.interactor.installEventFilter(self)  # double click on the colour bar
            plotter.add_axes()
            plotter.show_grid(xtitle="Patient X (mm)", ytitle="Patient Y (mm)",
                              ztitle="Patient Z (mm)")
            self.plot_area.removeWidget(self.plot_placeholder)
            self.plot_placeholder.deleteLater()
            self.plot_area.insertWidget(0, plotter.interactor, 1)  # above the ejection-fraction plot
            self.plotter = plotter
        except Exception as exc:  # noqa: BLE001
            self._plotter_failed = True
            self.plot_placeholder.setText(
                f"Could not create the 3D view:\n{exc}\n\nThe other tabs still work.")
            traceback.print_exc()
            return
        self._initialised = True
        self.refresh()

    def shutdown(self):
        self.play_timer.stop()
        self.render_timer.stop()
        if self.plotter is not None:
            self.plotter.close()

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    @property
    def current_phase(self):
        return self.phases[self.phase_slider.value()]

    def active_results(self):
        """Result folders drawn for the chosen display mode."""
        return RESULT_MODES[self.result_combo.currentIndex()][1]

    def _folder(self, result):
        return self.ctx.result_dir(result)

    def displacement_status(self, result):
        """{'exists', 'method', 'wall'} of one result: whether every frame has a displacement file, which
        Displacement method made it (stored in the file) and whether the segmentation has a wall."""
        cache = self.__dict__.setdefault("status_cache", {})
        if result in cache:
            return cache[result]
        status = {"exists": False, "method": None, "wall": True}
        folder, phases = Path(self._folder(result)), list(self.phases_by_result.get(result) or [])
        try:
            for filename in (DISPLACEMENT_FILENAME, RV_DISPLACEMENT_FILENAME):
                paths = [folder / f"Phase_{p + 1:02d}" / filename for p in phases]
                if paths and all(p.is_file() for p in paths):
                    status["exists"] = True
                    with np.load(paths[-1], allow_pickle=False) as d:
                        status["method"] = str(d["register_on"]) if "register_on" in d else "image"
                    break
            if status["exists"] and self._reference(result) in phases:
                status["wall"] = bool(self._phase(result, self._reference(result))["myocardium"].any())
        except Exception:  # noqa: BLE001 - when in doubt keep everything available
            pass
        cache[result] = status
        return status

    def quantity_reasons(self):
        """{menu text: None or the reason} for the shown results together: a quantity is available only
        when every shown result offers it."""
        reasons = {name: None for name in FIELD_KEYS}
        for result in self.active_results():
            for name, why in field_reasons(self.displacement_status(result)).items():
                if why and not reasons[name]:
                    reasons[name] = (f"{slot_name(self.ctx, result)}: " if len(self.active_results()) > 1 else "") + why
        return reasons

    @staticmethod
    def set_choices(box, reasons, prefer=None):
        """Grey out the entries of a combo box that have a reason; the reason is their tooltip. When the
        chosen entry becomes unavailable the first available one is chosen."""
        model = box.model()
        for i in range(box.count()):
            why = reasons.get(box.itemText(i))
            model.item(i).setEnabled(not why)
            box.setItemData(i, why or "", Qt.ToolTipRole)
        changed = False
        if reasons.get(box.currentText()):
            order = sorted(range(box.count()), key=lambda i: box.itemText(i) != prefer)   # the preferred one first
            for i in order:
                if not reasons.get(box.itemText(i)):
                    box.blockSignals(True)       # the caller draws / renders afterwards
                    box.setCurrentIndex(i)
                    box.blockSignals(False)
                    changed = True
                    break
        return changed

    def update_availability(self):
        """Grey out what the computed displacement cannot give: the strain / displacement colourings, the
        deformed-ED geometry and the curve button."""
        if not hasattr(self, "colouring_combo"):
            return
        try:
            self._update_availability()
            self._availability_error = ""
        except Exception as error:  # noqa: BLE001 - this only greys out choices: it must never stop the viewer
            self._availability_error = str(error)

    def _update_availability(self):
        reasons = self.quantity_reasons()
        colour_reasons = dict(reasons)
        if len(self.active_results()) < 2:
            colour_reasons[DISTANCE_KEY] = ("The distance between results needs two results: choose "
                                            "'A and B side by side' or 'A and B overlaid'.")
        elif not same_patient(self.ctx):
            colour_reasons[DISTANCE_KEY] = ("The distance compares two segmentations of the SAME patient "
                                            "(A and B are different patients).")
        self.set_choices(self.colouring_combo, colour_reasons)
        every_result_has_fields = all(self.displacement_status(r)["exists"] for r in self.active_results())
        deform = {"Displacement-deformed ED": None if every_result_has_fields else NO_DISPLACEMENT_REASON}
        self.set_choices(self.geometry_source_combo, deform)
        usable = [n for n in STRAIN_KEYS if not reasons[n]]
        self.curve_button.setEnabled(bool(usable))
        self.curve_button.setToolTip(
            "Average of a field (circumferential, radial or longitudinal strain, displacement ...) over the "
            "whole surface, frame by frame." if usable else
            next((why for why in reasons.values() if why), NO_DISPLACEMENT_REASON))
        dialog = getattr(self, "curve_dialog", None)
        if dialog is not None and self.set_choices(dialog.field_combo, reasons, prefer="Circumferential strain"):
            dialog.data = {}                      # the quantity changed: draw it again when shown

    def _reference(self, result):
        """ED phase of one result (stored by Displacement, else detected from the cavity volumes)."""
        if result not in self.references:
            phases = self.phases_by_result.get(result) or []
            if not phases:
                raise ValueError(f"Slot {result} ({slot_name(self.ctx, result)}) has no segmented phases.")
            folder = self._folder(result)
            if not list_lv_phases(folder):  # right ventricle only: there is no LV volume to detect ED
                self.references[result] = phases[0]
                return phases[0]
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                reference = stored_reference_phase(folder, phases)
                if reference is None or reference not in phases:
                    reference = detect_ed_phase(folder, phases)[0]
            except Exception as error:  # noqa: BLE001
                reference = phases[0]
                QMessageBox.warning(self, APP_NAME,
                                    f"Could not detect the ED phase of slot {result}: {error}")
            finally:
                QApplication.restoreOverrideCursor()
            self.references[result] = reference
        return self.references[result]

    def _different(self):
        return not same_patient(self.ctx)

    def _phase_of(self, result, phase):
        """Phase of `result` shown while the slider is on `phase` (slot A's phase for two patients)."""
        if result == "A" or len(self.active_results()) < 2:
            return phase
        return self.matcher.partner(self.match_combo.currentData(), phase,
                                    self.phases_by_result["A"], self.phases_by_result["B"])

    phase_limit = 6              # frames of segmentation data kept (raised once the size of one frame is known)
    PHASE_CACHE_BUDGET = 300e6   # bytes of segmentation data kept in memory (all frames of one result if they fit)

    def _load_phase_shared(self, result, phase):
        """load_phase, with the coordinate grids shared between the frames of a result (they are the same
        in every frame), and the number of frames kept in memory worked out from the size of one."""
        data = load_phase(self._folder(result), phase)
        reference = self.__dict__.setdefault("_grid_ref", {}).get(result)
        if reference is None:
            self._grid_ref[result] = {n: data[n] for n in "xyz" if n in data}
        else:
            for name, grid in reference.items():
                if name in data and data[name].shape == grid.shape and np.array_equal(data[name], grid):
                    data[name] = grid
        size = sum(a.nbytes for k, a in data.items() if isinstance(a, np.ndarray) and k not in "xyz")
        rv = data.get("rv")
        if isinstance(rv, dict):
            size += sum(a.nbytes for a in rv.values() if isinstance(a, np.ndarray))
        self.phase_limit = int(min(200, max(6, self.PHASE_CACHE_BUDGET // max(size, 1))))
        return data

    def _phase(self, result, phase):
        return cached(self.phase_cache, (result, phase),
                      lambda: self._load_phase_shared(result, phase), getattr(self, "phase_limit", 6))

    def _displacement(self, result, phase, inverse, structure="lv"):
        return cached(self.disp_cache, (result, phase, inverse, structure),
                      lambda: self.load_displacement(result, phase, inverse, structure), 6)

    def _rv_reference(self, result):
        """ED phase of the right ventricle: the one stored in its displacement files (so a field
        computed on its own, with its own ED, always matches), else the LV's ED phase."""
        key = ("rv", result)
        if key not in self.references:
            found = None
            for phase in self.phases_by_result.get(result) or []:
                path = Path(self._folder(result)) / f"Phase_{phase + 1:02d}" / RV_DISPLACEMENT_FILENAME
                if path.is_file():
                    try:
                        with np.load(path, allow_pickle=False) as data:
                            if "reference_phase" in data:
                                found = int(data["reference_phase"])
                                break
                    except Exception:  # noqa: BLE001
                        pass
            self.references[key] = found if found is not None else self._reference(result)
        return self.references[key]

    def _strain_fields(self, result, phase):
        def compute():
            forward = self._displacement(result, phase, False)
            return calculate_anatomical_strain_fields(
                forward, self._phase(result, self._reference(result)), displacement_sign=1.0)
        return cached(self.strain_cache, (result, phase), compute, 3)

    def load_displacement(self, result, phase_index, inverse=False, structure="lv"):
        """Forward (ED->phase) or inverse (phase->ED) displacement data of one result
        (structure 'lv' or 'rv': each has its own file)."""
        filename = RV_DISPLACEMENT_FILENAME if structure == "rv" else DISPLACEMENT_FILENAME
        path = Path(self._folder(result)) / f"Phase_{phase_index + 1:02d}" / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Displacement field of result {result} not found: {path}\n"
                "Run Displacement for that result first.")

        with np.load(path, allow_pickle=False) as data:
            stored_reference = int(data["reference_phase"]) if "reference_phase" in data else None
            prefix = "inverse_" if inverse else ""
            required = (f"{prefix}displacement", f"{prefix}spacing",
                        f"{prefix}direction", f"{prefix}origin")
            missing = [k for k in required if k not in data]
            if missing:
                raise KeyError(
                    f"{path.name} does not contain {'inverse ' if inverse else ''}displacement "
                    f"arrays: {missing}. Re-run Displacement"
                    + (" with 'Also compute inverse fields' ticked." if inverse else "."))
            field = data[f"{prefix}displacement"].astype(np.float32)
            spacing = data[f"{prefix}spacing"].astype(np.float64)
            direction = data[f"{prefix}direction"].astype(np.float64).reshape(3, 3)
            origin = data[f"{prefix}origin"].astype(np.float64)

        reference = self._rv_reference(result) if structure == "rv" else self._reference(result)
        if stored_reference is not None and stored_reference != reference:
            raise ValueError(
                f"{path.name} was calculated relative to phase {stored_reference + 1:02d}, but the "
                f"viewer reference of result {result} is {reference + 1:02d}. Re-run Displacement.")
        if field.ndim != 4 or field.shape[-1] != 3:
            raise ValueError(f"Expected displacement array (z,y,x,3), got {field.shape}")
        return {"field": field, "spacing": spacing, "direction": direction, "origin": origin}

    @staticmethod
    def _heart_mask(phase):
        """Voxels that mark where the heart is: the LV, or the RV when the result has no LV."""
        if phase["outer"].any() or phase.get("rv") is None:
            return phase["outer"]
        return phase["rv"]["outer"]

    def _side_by_side_shift(self):
        """Sideways offset (mm, patient x) that puts B just beside A, the same for every phase."""
        lows, highs = [], []
        for result in ("A", "B"):
            phase = self._phase(result, self._reference(result))
            xs = phase["x"][self._heart_mask(phase)]
            if xs.size == 0:
                xs = phase["x"]
            lows.append(float(np.min(xs)))
            highs.append(float(np.max(xs)))
        return max(highs) - min(lows) + SIDE_BY_SIDE_GAP_MM

    def _centroid(self, result):
        """Centre (patient mm) of a result's outer LV at its ED reference phase."""
        phase = self._phase(result, self._reference(result))
        mask = self._heart_mask(phase)
        if not mask.any():
            mask = np.ones_like(mask)
        return np.array([float(np.mean(phase[k][mask])) for k in ("x", "y", "z")])

    def _display_offset(self, mode):
        """Translation (mm) applied to result B for display; the same for every phase.

        One patient (two segmentations): side by side moves B sideways only; overlaid moves nothing.
        Two patients have unrelated patient coordinates, so B is moved onto A's position first:
        side by side then sets it beside A, overlaid places the two LV centres on top of each other."""
        if same_patient(self.ctx):
            if mode == MODE_SIDE_BY_SIDE:
                return np.array([self._side_by_side_shift(), 0.0, 0.0])
            return np.zeros(3)
        align = self._centroid("A") - self._centroid("B")
        if mode != MODE_SIDE_BY_SIDE:
            return align
        extent = {}
        for result in ("A", "B"):
            phase = self._phase(result, self._reference(result))
            mask = self._heart_mask(phase)
            xs = phase["x"][mask] if mask.any() else phase["x"]
            extent[result] = (float(np.min(xs)), float(np.max(xs)))
        # after alignment B is centred on A; push it right until the hearts are a gap apart
        half_b = 0.5 * (extent["B"][1] - extent["B"][0])
        half_a = 0.5 * (extent["A"][1] - extent["A"][0])
        align[0] += half_a + half_b + SIDE_BY_SIDE_GAP_MM
        return align

    def clear_surfaces(self):
        if self.plotter is not None:
            for actor in self.surface_actors.values():
                self.plotter.remove_actor(actor, reset_camera=False, render=False)
        self.surface_actors = {}
        self.current_meshes = {}
        self.current_parts = {}

    def compute_phases(self, wanted=None):
        """Phases shown for the chosen display mode; returns False when nothing can be drawn."""
        results = self.active_results()
        empty = [r for r in results if not self.phases_by_result.get(r)]
        if not empty and len(results) == 2 and self._different():
            self.phases = list(self.phases_by_result["A"])  # slot B follows through phase matching
        else:
            self.phases = [] if empty else shared_phases(
                {r: self.phases_by_result[r] for r in results})
        if hasattr(self.match_combo, "setEnabled"):
            self.match_combo.setEnabled(len(results) == 2)  # also for two models on one patient
            if hasattr(self, "match_title") and hasattr(self.match_title, "setEnabled"):
                self.match_title.setEnabled(len(results) == 2)
        if not self.phases:
            self.clear_surfaces()
            self.info_rows, self.distance_rows = [], []
            self.show_info_tables()
            self.phase_slider.setEnabled(False)
            if empty:
                text = (f"Slot {', '.join(empty)} has no segmented phases. Run Segment "
                        "and save to that slot, or check the folders on the Setup tab.")
            else:
                text = "Slot A and slot B have no phase in common."
            self.info_label.setText(text)
            self.plotter.render()
            return False
        self.phase_slider.setEnabled(True)
        start = wanted if wanted in self.phases else (
            DEFAULT_PHASE if DEFAULT_PHASE in self.phases else self.phases[0])
        self.phase_slider.blockSignals(True)
        self.phase_slider.setRange(0, len(self.phases) - 1)
        self.phase_slider.setValue(self.phases.index(start))
        self.phase_slider.blockSignals(False)
        self.phase_label.setText(self.phase_text(start))
        return True

    def available_parts(self, phase_value=None):
        """Surfaces that have data in at least one shown result (at the shown phase, else the first
        phase it has): {part: True}. Used to pick something sensible when a result lacks a wall."""
        found = set()
        for result in self.active_results():
            phases = self.phases_by_result.get(result) or []
            if not phases:
                continue
            try:
                phase = self._phase_of(result, phase_value) if phase_value is not None else phases[0]
                data = self._phase(result, phase)
                if data.get("has_lv", True):
                    if data["myocardium"].any():
                        found.add("LV Wall")
                    if data["inner"].any():
                        found.add("LV Cavity")
                rv = data.get("rv")
                if rv is not None:
                    if rv["wall"].any():
                        found.add("RV Wall")
                    if rv["inner"].any():
                        found.add("RV Cavity")
            except Exception:  # noqa: BLE001 - the render reports real problems
                continue
        return found

    def choose_surfaces(self):
        """If none of the ticked surfaces has data (e.g. LV Wall ticked, but the result is cavity-only
        like Rule-Based), tick the first one that has, so the viewer does not open on an empty scene."""
        if not self.phases:
            return
        phase = self.phases[self.phase_slider.value()]
        available = self.available_parts(phase)
        if not available or any(p in available for p in self.selected_surfaces()):
            return
        first = next(p for p in SURFACE_PARTS if p in available)
        for part, box in self.surface_checks.items():
            box.blockSignals(True)
            box.setChecked(part == first)
            box.blockSignals(False)

    def refresh(self):
        """(Re)scan both result folders."""
        if self.plotter is None or not self._initialised:
            return
        self.play_timer.stop()
        self.playing = False
        self.play_button.setText("Play cardiac cycle")
        for cache in (self.phase_cache, self.disp_cache, self.strain_cache, self.mesh_cache, self.align_cache):
            cache.clear()
        self._grid_ref = {}
        self._prefetch_skip = set()
        self.curve_cache = {}
        self.matcher.clear()
        self.volume_cache = {}
        self.bounds_cache = {}
        self.references = {}

        wanted = self.phases[self.phase_slider.value()] if self.phases else DEFAULT_PHASE
        for result in RESULT_KEYS:
            folder = Path(self._folder(result))
            self.phases_by_result[result] = list_phases(folder) if folder.is_dir() else []
        self.first_render = True
        self.status_cache = {}
        if self.compute_phases(wanted):
            self.update_availability()
            self.choose_surfaces()
            self.render()
        else:
            self.update_availability()

    def result_mode_changed(self, *_):
        if self.plotter is None or not self._initialised:
            return
        current = self.phases[self.phase_slider.value()] if self.phases else DEFAULT_PHASE
        self.first_render = True
        if self.compute_phases(current):
            self.update_availability()
            self.choose_surfaces()
            self.render()

    # --------------------------------------------------------
    # RENDER
    # --------------------------------------------------------

    def phase_text(self, phase):
        """Same wording as the 2D Viewer: the phase number, then the frame count (k/N)."""
        try:
            return f"Phase {phase + 1:02d}  ({self.phases.index(phase) + 1}/{len(self.phases)})"
        except ValueError:
            return f"Phase {phase + 1:02d}"

    def phase_slider_changed(self, _value):
        if self.phases:
            self.phase_label.setText(self.phase_text(self.current_phase))
            self._sync_ef_slider()
            self.prefetch_timer.stop()
            if not self.render_timer.isActive():   # not restarted by every move: the picture keeps up with the slider
                self.render_timer.start()

    # --- ejection-fraction plot ---
    def _sync_ef_slider(self):
        slider = getattr(self, "ef_slider", None)
        if slider is None:
            return
        slider.blockSignals(True)
        slider.setRange(0, max(len(self.phases) - 1, 0))
        slider.setValue(self.phase_slider.value())
        slider.blockSignals(False)

    def ef_slider_changed(self, value):
        if self.phases and value != self.phase_slider.value():
            self.phase_slider.setValue(int(value))  # triggers the normal phase update

    def _ef_mode(self):
        combo = getattr(self, "ef_axis_combo", None)
        return combo.currentData() if combo is not None else "frame"

    def ef_frame_picked(self, value):
        """A click in the plot: `value` is a frame number or a cycle position (see the x-axis)."""
        if not self.phases:
            return
        if self._ef_mode() == "cycle":
            result = self.active_results()[0]
            phases = list(self.phases_by_result[result])
            positions = cycle_positions(self._volumes(result))[0]
            candidates = [(p, positions[phases.index(p)]) for p in self.phases if p in phases]
            if candidates:
                distance = [min(abs(pos - value) % 2.0, 2.0 - abs(pos - value) % 2.0)
                            for _, pos in candidates]
                self.phase_slider.setValue(self.phases.index(candidates[int(np.argmin(distance))][0]))
            return
        self.phase_slider.setValue(nearest_frame_index(self.phases, value))

    def _volumes(self, result):
        if result not in self.volume_cache:
            phases = self.phases_by_result.get(result) or []
            self.volume_cache[result] = np.asarray(cavity_volumes(self._folder(result), phases))
        return self.volume_cache[result]

    def kpis_for(self, result):
        """heart_kpis() of one result, or None when it has no left ventricle."""
        phases = list(self.phases_by_result.get(result) or [])
        folder = self._folder(result)
        if not phases or not list_lv_phases(folder):
            return None
        volumes = self._volumes(result)
        reference = self._reference(result)
        ed_index = phases.index(reference) if reference in phases else int(np.argmax(volumes))
        myocardium = None
        try:
            data = self._phase(result, phases[ed_index])
            sx, sy, sz = calculate_voxel_spacing(data["x"], data["y"], data["z"])
            voxels = int(np.count_nonzero(data["myocardium"]))
            myocardium = float(voxels) * sx * sy * sz if voxels else None  # no wall in the result: mass n/a
        except Exception as error:  # noqa: BLE001 - the other numbers are still useful
            print("Myocardial mass not available:", error)
        try:
            times = phase_times(folder, phases)
        except Exception:  # noqa: BLE001
            times = None
        header_rate = None
        try:
            header_rate = dicom_heart_rate(self._phase(result, phases[ed_index]).get("source_files"))
        except Exception:  # noqa: BLE001
            pass
        kpis = heart_kpis(volumes, ed_index, myocardium, times, phases, header_rate)
        return kpis

    def refresh_kpis(self):
        dialog = getattr(self, "kpi_dialog", None)
        if dialog is None:
            return
        results = self.active_results() if self.phases else []
        names, values, problems = [], [], []
        for result in results:
            names.append(slot_name(self.ctx, result))
            try:
                values.append(self.kpis_for(result))
            except Exception as error:  # noqa: BLE001
                values.append(None)
                problems.append(f"{names[-1]}: {error}")
        note = ("The trigger-time heart rate is an estimate (it assumes the frames cover one whole "
                "beat); the DICOM one is what the scanner recorded, when present. Mass assumes "
                f"{MYOCARDIAL_DENSITY} g/mL. Hover over a row for its definition. Values that "
                "cannot be worked out show n/a.")
        if problems:
            note += "\n" + "\n".join(problems)
        dialog.show_values(names, values, note)

    # --------------------------------------------------------
    # CURVES OF A FIELD AVERAGED OVER A SURFACE
    # --------------------------------------------------------

    def surface_curve(self, result, part, key, progress=True, exclude_caps=True, trim_slices=0):
        """Average of one field over a surface in every frame of a result.

        The surface is the ED surface (so every frame averages the same material points); the field
        of each frame is read at its vertices. Returns {'frames', 'mean', 'sd', 'median'}. Slow the
        first time (strain of every frame), remembered afterwards until the folders are rescanned."""
        phases = list(self.phases_by_result.get(result) or [])
        reference = self._reference(result)
        cache_key = (result, part, key, self.sdf_spin.value(), self.iteration_spin.value(),
                     self.relax_spin.value(), self.close_ends_check.isChecked(), reference, bool(exclude_caps), int(trim_slices))
        if cache_key in self.curve_cache:
            return self.curve_cache[cache_key]
        if reference not in phases or len(phases) < 2:
            raise ValueError("needs a result with an end-diastolic frame and at least two frames")
        data = self._phase(result, reference)
        mask = self.select_mask(data, part)
        if not mask.any():
            raise ValueError(f"no {part} in the ED frame")
        mesh, _ = reconstruct_sdf_mesh(
            mask=mask, x=data["x"], y=data["y"], z=data["z"], smoothing_mm=self.sdf_spin.value(),
            mesh_iterations=self.iteration_spin.value(), relaxation=self.relax_spin.value(),
            close_ends=self.close_ends_check.isChecked())
        basis = local_basis(mesh.points, data) if key in COMPONENT_KEYS.values() else None
        weights, dropped = vertex_areas(mesh), 0
        total_area = float(weights.sum())
        if exclude_caps:
            grid = [np.asarray(data[name], dtype=np.float64) for name in "xyz"]
            if grid[0].shape[0] > 1:
                axis = np.array([g[1, 0, 0] - g[0, 0, 0] for g in grid])
                if np.linalg.norm(axis) > 1e-9:
                    weights, dropped = lateral_weights(mesh, axis, float(np.linalg.norm(axis)), trim_slices=int(trim_slices))
        dialog = None
        if progress and QApplication.instance() is not None:
            dialog = QProgressDialog(f"Averaging {part} over {len(phases)} frames...", "Cancel", 0, len(phases), self)
            dialog.setWindowModality(Qt.WindowModal)
            dialog.setMinimumDuration(0)
        out = {"frames": [], "mean": [], "sd": [], "median": [],
               "vertices": int(len(weights)), "dropped": dropped,
               "area_left_out_pct": 100.0 * (1.0 - float(weights.sum()) / total_area) if total_area > 0 else 0.0}
        normal_strain = key in STRAIN_KEYS.values() and key != "Strain_Volumetric_pct"
        if normal_strain:   # the same curve as engineering strain (L / L_ED - 1), converted point by point
            out.update(mean_eng=[], sd_eng=[], median_eng=[])
        try:
            for n, phase in enumerate(phases):
                if dialog is not None:
                    dialog.setValue(n)
                    QApplication.processEvents()
                    if dialog.wasCanceled():
                        raise Cancelled()
                values = self._surface_field(result, phase, reference, mesh, key, basis)
                mean, sd, median = surface_statistics(values, weights)
                out["frames"].append(int(phase)); out["mean"].append(mean)
                out["sd"].append(sd); out["median"].append(median)
                if normal_strain:
                    stretch = np.sqrt(np.clip(1.0 + 2.0 * np.asarray(values, dtype=np.float64) / 100.0, 0.0, None))
                    mean, sd, median = surface_statistics((stretch - 1.0) * 100.0, weights)
                    out["mean_eng"].append(mean); out["sd_eng"].append(sd); out["median_eng"].append(median)
        finally:
            if dialog is not None:
                dialog.setValue(len(phases))
        self.curve_cache[cache_key] = out
        return out

    def outline_curve(self, result):
        """Circumferential strain of the wall from the length of its mid-thickness line in every slice (no
        registration): the line half way between the cavity outline and the outer outline (the cavity
        outline itself when the result has no wall). Returns {'frames', 'gl', 'eng', 'used'} (strain in %)."""
        phases = list(self.phases_by_result.get(result) or [])
        reference = self._reference(result)
        key = ("outline_mid", result, reference)
        if key in self.curve_cache:
            return self.curve_cache[key]
        if reference not in phases or len(phases) < 2:
            raise ValueError("needs a result with an end-diastolic frame and at least two frames")
        lengths = []
        for phase in phases:
            data = self._phase(result, phase)
            inner, x, y, z = data["inner"], data["x"], data["y"], data["z"]
            outer = data["outer"] if "outer" in data else inner
            row = []
            for k in range(inner.shape[0]):
                if not inner[k].any():
                    row.append(0.0)
                    continue
                step_col = np.array([g[k, 0, 1] - g[k, 0, 0] for g in (x, y, z)]) if inner.shape[2] > 1 else np.zeros(3)
                step_row = np.array([g[k, 1, 0] - g[k, 0, 0] for g in (x, y, z)]) if inner.shape[1] > 1 else np.zeros(3)
                row.append(mid_wall_perimeter(inner[k], outer[k], float(np.linalg.norm(step_row)),
                                              float(np.linalg.norm(step_col))))
            lengths.append(row)
        result_dict = outline_strain(lengths, phases.index(reference))
        result_dict["frames"] = [int(p) for p in phases]
        result_dict["slices"] = int(lengths and len(lengths[0]))
        self.curve_cache[key] = result_dict
        return result_dict

    def has_wall(self, result):
        """True when the segmentation of this result has a wall (myocardium) at its ED frame."""
        try:
            return bool(self._phase(result, self._reference(result))["myocardium"].any())
        except Exception:  # noqa: BLE001
            return False

    def wall_curve(self, result):
        """Radial strain (wall thickening) from the outlines alone (no registration). In every slice the wall
        thickness is the wall area (between the cavity outline and the outer outline) divided by the length of
        the mid-thickness line; it is compared with the thickness at ED. Returns {'frames', 'gl', 'eng', 'used'} (strain in %)."""
        phases = list(self.phases_by_result.get(result) or [])
        reference = self._reference(result)
        key = ("wall", result, reference)
        if key in self.curve_cache:
            return self.curve_cache[key]
        if reference not in phases or len(phases) < 2:
            raise ValueError("needs a result with an end-diastolic frame and at least two frames")
        if not self.has_wall(result):
            raise ValueError("this result has no wall (cavity-only segmentation)")
        thickness, areas = [], []
        for phase in phases:
            data = self._phase(result, phase)
            outer, inner, x, y, z = data["outer"], data["inner"], data["x"], data["y"], data["z"]
            t_row, a_row = [], []
            for k in range(outer.shape[0]):
                step_col = np.array([g[k, 0, 1] - g[k, 0, 0] for g in (x, y, z)]) if outer.shape[2] > 1 else np.zeros(3)
                step_row = np.array([g[k, 1, 0] - g[k, 0, 0] for g in (x, y, z)]) if outer.shape[1] > 1 else np.zeros(3)
                row_mm, col_mm = float(np.linalg.norm(step_row)), float(np.linalg.norm(step_col))
                wall = outer[k] & ~inner[k]
                if not inner[k].any() or not wall.any():
                    t_row.append(0.0); a_row.append(0.0)
                    continue
                area = float(wall.sum()) * row_mm * col_mm
                mid_length = mid_wall_perimeter(inner[k], outer[k], row_mm, col_mm)
                t_row.append(area / mid_length if mid_length > 0 else 0.0)
                a_row.append(area)
            thickness.append(t_row); areas.append(a_row)
        out = thickness_strain(thickness, areas, phases.index(reference))
        out["frames"] = [int(p) for p in phases]
        out["slices"] = int(thickness and len(thickness[0]))
        self.curve_cache[key] = out
        return out

    def _surface_field(self, result, phase, reference, mesh, key, basis=None):
        """The field `key` of one frame at the vertices of the ED surface (0 at ED itself)."""
        if phase == reference:
            return np.zeros(len(mesh.points))
        forward = self._displacement(result, phase, False)
        if key in STRAIN_KEYS.values():
            fields = self._strain_fields(result, phase)
            return sample_scalar_field_at_points(mesh.points, fields[key], forward)
        vectors, _ = sample_displacement_on_mesh(mesh, forward)
        if key == "Displacement_RadialPct":
            return 100.0 * np.sum(vectors * basis[0], axis=1) / np.maximum(basis[3], 1.0)
        if key in COMPONENT_KEYS.values():
            direction = basis[("Displacement_Radial_mm", "Displacement_Axial_mm",
                               "Displacement_Circumferential_mm").index(key)]
            return np.sum(vectors * direction, axis=1)
        if key == "Displacement_Magnitude_mm":
            return np.linalg.norm(vectors, axis=1)
        return vectors[:, "XYZ".index(key.split("_")[1])]

    def open_curve_dialog(self):
        if not self.phases:
            QMessageBox.information(self, APP_NAME, "There are no phases to plot yet.")
            return
        if getattr(self, "curve_dialog", None) is None:
            self.curve_dialog = SurfaceCurveDialog(self)
        self.curve_dialog.prepare()
        self.curve_dialog.show()
        self.curve_dialog.raise_()
        self.curve_dialog.activateWindow()
        if not self.curve_dialog.data:
            self.curve_dialog.draw()

    def update_curve_cursors(self, shown=None):
        dialog = getattr(self, "curve_dialog", None)
        if dialog is None or not dialog.data or not self.phases:
            return
        phase = self.current_phase
        dialog.plot.set_cursors({k: self._phase_of(curve_result(k), phase) for k in dialog.data})

    def open_kpi_summary(self):
        self.refresh_kpis()
        self.kpi_dialog.show()
        self.kpi_dialog.raise_()
        self.kpi_dialog.activateWindow()

    def update_ef_plot(self, results, shown):
        """Redraw the ejection-fraction curves and report EDV, ESV and the overall EF."""
        if getattr(self, "ef_plot", None) is None:
            return
        curves, cursors, names, lines = {}, {}, {}, []
        try:
            for result in results:
                phases = list(self.phases_by_result[result])
                volumes = self._volumes(result)
                reference = self._reference(result)
                ed_index = phases.index(reference) if reference in phases else int(np.argmax(volumes))
                ef = ejection_fraction_curve(volumes, ed_index)
                edv, esv, es_index, overall = ejection_fraction_summary(volumes, ed_index)
                if self._ef_mode() == "cycle":
                    positions = cycle_positions(volumes)[0]
                    order = np.argsort(positions)
                    xs = np.append(positions[order], 2.0)  # the cycle closes: 2 is ED again
                    ys = np.append(ef[order], ef[order][0])
                    curves[result] = (xs, ys)
                    cursors[result] = float(positions[phases.index(shown[result])]) \
                        if shown[result] in phases else 0.0
                else:
                    curves[result] = (np.asarray(phases, dtype=float), ef)
                    cursors[result] = float(shown[result])
                names[result] = slot_name(self.ctx, result)
                now = ef[phases.index(shown[result])] if shown[result] in phases else float("nan")
                lines.append(f"{names[result]}: EDV {edv / 1000.0:.1f} mL (frame {phases[ed_index] + 1:02d}), "
                             f"ESV {esv / 1000.0:.1f} mL (frame {phases[es_index] + 1:02d}), overall EF "
                             f"{overall:.1f} %  |  this frame {shown[result] + 1:02d}: {now:.1f} %")
        except Exception as error:  # noqa: BLE001  (the 3D view must not fail because of this plot)
            curves, cursors, names = {}, {}, {}
            lines = [f"Ejection fraction not available: {error}"]
        self.ef_plot.set_data(curves, cursors, names, self._ef_mode())
        problem = "\n".join(lines) if not curves else ""  # the numbers are in the table now
        self.ef_label.setText(problem)
        self.ef_label.setVisible(bool(problem))
        self._sync_ef_slider()

    def selected_surfaces(self):
        """The ticked surfaces, in a fixed order."""
        return [part for part in SURFACE_PARTS if self.surface_checks[part].isChecked()]

    def lv_slice_text(self, phase_data, part):
        """Slices holding this surface, plus the slices holding any LV segmentation (wall or cavity)
        when that is more: the 2D Viewer counts slices that way."""
        text = slice_text(self.select_mask(phase_data, part))
        anywhere = slice_text(np.asarray(phase_data["outer"], bool) | np.asarray(phase_data["inner"], bool))
        return text if anywhere.split(" of ")[0] == text.split(" of ")[0] else f"{text} (LV: {anywhere.split(' of ')[0]})"

    def select_mask(self, phase_data, selection="LV Wall"):
        if selection == "LV Wall":
            return phase_data["myocardium"]
        if selection == "LV Cavity":
            return phase_data["inner"]
        return phase_data["outer"]

    def _alignment(self, result):
        """slice_alignment() of this result (from its ED frame), or None when it is switched off or there is no LV
        or too little of it. Remembered per result."""
        if not self.align_check.isChecked():
            return None
        if result not in self.align_cache:
            try:
                reference = self._reference(result)
                data = self._phase(result, reference)
                self.align_cache[result] = slice_alignment(data) if data.get("has_lv", True) else None
            except Exception:  # noqa: BLE001 - the picture is then simply not aligned
                self.align_cache[result] = None
        self._show_alignment_size()
        return self.align_cache[result]

    def _show_alignment_size(self):
        """Tell how large the slice shifts are, next to the tick box."""
        sizes = [f"{self.align_cache[r]['largest_mm']:.1f}" for r in sorted(self.align_cache) if self.align_cache[r]]
        base = "Align the slices (removes breath-hold offsets"
        self.align_check.setText(base + (f"; largest shift {' / '.join(sizes)} mm)" if sizes else ")"))

    MESH_CACHE_LIMIT = 300  # finished surfaces kept (2 results x 2 surfaces x 50 phases = 200)

    def _surface_key(self, result, phase, geometry_source, colouring, part):
        return (result, phase, geometry_source, colouring, part,
                self.sdf_spin.value(), self.iteration_spin.value(), self.relax_spin.value(),
                self.close_ends_check.isChecked(), self.align_check.isChecked(), self.gap_spin.value(),
                self.deformation_scale_spin.value() if geometry_source == "Displacement-deformed ED" else None)

    def _build_surface(self, result, phase, geometry_source, colouring, part="LV Wall"):
        """Mesh of one result for the selected phase, with displacement/strain scalars.

        Finished surfaces are remembered (keyed by everything that shapes them), so going back to
        a phase that was already shown does not mesh it again. The caller gets a copy, because it
        moves and colours the mesh afterwards."""
        key = self._surface_key(result, phase, geometry_source, colouring, part)
        hit = self.mesh_cache.get(key)
        if hit is None:
            hit = self._build_surface_uncached(result, phase, geometry_source, colouring, part)
            self.mesh_cache[key] = {**hit, "mesh": hit["mesh"].copy()}
            while len(self.mesh_cache) > self.MESH_CACHE_LIMIT:
                self.mesh_cache.popitem(last=False)
            return hit
        self.mesh_cache.move_to_end(key)
        return {**hit, "mesh": hit["mesh"].copy()}

    def _build_surface_uncached(self, result, phase, geometry_source, colouring, part="LV Wall"):
        reference = self._reference(result)
        strain_mode = colouring in STRAIN_KEYS
        geometry_phase = phase if geometry_source == "Actual selected phase" else reference
        phase_data = self._phase(result, geometry_phase)
        mesh, spacing = reconstruct_sdf_mesh(
            mask=fill_slice_gaps(self.select_mask(phase_data, part), self.gap_spin.value()),
            x=phase_data["x"], y=phase_data["y"], z=phase_data["z"],
            smoothing_mm=self.sdf_spin.value(),
            mesh_iterations=self.iteration_spin.value(),
            relaxation=self.relax_spin.value(),
            close_ends=self.close_ends_check.isChecked(),
        )

        # Displacement vectors on the geometry being displayed (only when something needs them).
        vectors = None
        inverse_vectors = None
        if (colouring in DISPLACEMENT_KEYS or strain_mode
                or geometry_source == "Displacement-deformed ED"):
            if geometry_source == "Actual selected phase":
                inverse_data = self._displacement(result, phase, True)
                inverse_vectors, _ = sample_displacement_on_mesh(mesh, inverse_data)
                vectors = -inverse_vectors  # ED -> phase on the phase mesh
            else:
                forward_data = self._displacement(result, phase, False)
                vectors, _ = sample_displacement_on_mesh(mesh, forward_data)

        scalar_name = None
        if strain_mode:
            # Lagrangian strain lives on the ED grid; map phase-mesh vertices
            # back to ED material coordinates when needed.
            strain_fields = self._strain_fields(result, phase)
            forward_data = self._displacement(result, phase, False)
            scalar_name = STRAIN_KEYS[colouring]
            ed_points = (mesh.points + inverse_vectors
                         if geometry_source == "Actual selected phase" else mesh.points)
            mesh[scalar_name] = sample_scalar_field_at_points(
                ed_points, strain_fields[scalar_name], forward_data)
        elif colouring in DISPLACEMENT_KEYS:
            magnitude = np.linalg.norm(vectors, axis=1).astype(np.float32)
            mesh["Displacement_Magnitude_mm"] = magnitude
            mesh["Displacement_X_mm"] = vectors[:, 0]
            mesh["Displacement_Y_mm"] = vectors[:, 1]
            mesh["Displacement_Z_mm"] = vectors[:, 2]
            scalar_name = DISPLACEMENT_KEYS[colouring]

        # Deform only after scalar interpolation so strain is sampled at ED vertices.
        if geometry_source == "Displacement-deformed ED":
            scale = float(self.deformation_scale_spin.value())
            mesh.points = np.asarray(mesh.points).copy() + scale * vectors

        alignment = self._alignment(result)                     # the picture only: values were sampled before
        if alignment is not None:
            mesh.points = apply_slice_alignment(mesh.points, alignment)

        return {"mesh": mesh, "spacing": spacing, "scalar": scalar_name,
                "geometry_phase": geometry_phase, "reference": reference}

    @staticmethod
    def colour_settings(colouring, scalar_name):
        """(limits, colour map name, label). One colour map family, coolwarm, with grey at 0: signed quantities
        have symmetric limits; magnitudes and distances run from 0 (grey) to red. Circumferential strain is
        drawn the other way round (blue = positive = lengthening, red = negative = shortening); radial strain
        and everything else signed: blue negative, red positive."""
        if colouring == DISTANCE_KEY:
            return DISTANCE_CLIM_MM, "coolwarm_upper", "Distance to the other result (mm)"
        if colouring in STRAIN_KEYS:
            clim = (-50.0, 50.0) if colouring == "Volumetric strain" else (-30.0, 30.0)
            name = "coolwarm_r" if STRAIN_KEYS[colouring] == "Strain_Circumferential_pct" else "coolwarm"
            return clim, name, f"{colouring} (%)"
        if scalar_name == "Displacement_Magnitude_mm":
            return DISPLACEMENT_CLIM_MM, "coolwarm_upper", "ED-to-phase displacement (mm)"
        limit = float(DISPLACEMENT_CLIM_MM[1])
        return (-limit, limit), "coolwarm", f"ED-to-phase {colouring} (mm)"

    def _remember_bar(self):
        """Keep the place and size the colour bar was dragged to, for the next redraw."""
        if getattr(self, "_keep_bar_geometry", False):
            self._keep_bar_geometry = False
            return
        try:
            bars = list(self.plotter.scalar_bars.values())
            if bars:
                (x, y), width, height = bars[0].GetPosition(), bars[0].GetWidth(), bars[0].GetHeight()
                self.bar_geometry = {"position_x": float(x), "position_y": float(y),
                                     "width": float(width), "height": float(height)}
        except Exception:  # noqa: BLE001 - keeping the default place is fine
            pass

    def scale_settings(self, colouring, scalar_name):
        """colour_settings() with the limits the user typed after a double click; the colour map object is
        stretched so that grey sits at 0 for these limits."""
        clim, cmap, title = self.colour_settings(colouring, scalar_name)
        custom = getattr(self, "scale_overrides", {}).get(colouring, {})
        clim = custom.get("clim", clim)
        return clim, colour_map(cmap, clim), custom.get("title") or title

    def _bars(self):
        try:
            return list(self.plotter.scalar_bars.values())
        except Exception:  # noqa: BLE001
            return []

    def _bar_rect(self):
        """(x, y, width, height) of the colour bar as fractions of the 3D window, or None."""
        for bar in self._bars():
            try:
                (bx, by), bw, bh = bar.GetPosition(), bar.GetWidth(), bar.GetHeight()
                return float(bx), float(by), float(bw), float(bh)
            except Exception:  # noqa: BLE001
                continue
        return None

    def _set_bar(self, rect):
        """Put the colour bar at rect (kept inside the window) and remember it for redraws."""
        bx, by, bw, bh = rect
        bw, bh = min(bw, 1.0), min(bh, 1.0)
        bx, by = min(max(bx, 0.0), 1.0 - bw), min(max(by, 0.0), 1.0 - bh)
        for bar in self._bars():
            try:
                bar.SetPosition(bx, by)
                bar.SetWidth(bw)
                bar.SetHeight(bh)
            except Exception:  # noqa: BLE001
                pass
        self.bar_geometry = {"position_x": bx, "position_y": by, "width": bw, "height": bh}
        if self.plotter is not None:
            self.plotter.render()

    def _apply_bar_geometry(self):
        """After a redraw: put the new colour bar where the user left the old one."""
        g = getattr(self, "bar_geometry", {})
        if g and "position_x" in g:
            self._set_bar((g["position_x"], g["position_y"], g["width"], g["height"]))
        elif g:  # only a size was typed: keep the default place
            rect = self._bar_rect()
            if rect:
                self._set_bar((rect[0], rect[1], g["width"], g["height"]))

    def _zone_at(self, pos):
        widget = self.plotter.interactor
        width, height = widget.width(), widget.height()
        rect = self._bar_rect()
        if not (width and height and rect):
            return None
        return bar_zone(rect, pos.x() / width, 1.0 - pos.y() / height, 10.0 / width, 10.0 / height)

    CURSORS = {"move": Qt.SizeAllCursor, "resize:tr": Qt.SizeBDiagCursor,
               "resize:bl": Qt.SizeBDiagCursor, "resize:tl": Qt.SizeFDiagCursor,
               "resize:br": Qt.SizeFDiagCursor}

    def eventFilter(self, obj, event):
        """Colour bar: drag the middle to move it, drag a corner to resize it, double-click for
        limits, colour map, label and size."""
        plotter = getattr(self, "plotter", None)
        if plotter is None or obj is not plotter.interactor:
            return super().eventFilter(obj, event)
        kind = event.type()
        drag = getattr(self, "_bar_drag", None)
        if kind == QEvent.MouseButtonDblClick and event.button() == Qt.LeftButton \
                and self._zone_at(event.pos()):
            self.edit_colour_scale()
            return True
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            zone = self._zone_at(event.pos())
            if zone:
                self._bar_drag = (zone, self._bar_rect(), event.pos())
                return True
        elif kind == QEvent.MouseMove:
            if drag:
                zone, rect, start = drag
                width, height = plotter.interactor.width(), plotter.interactor.height()
                self._set_bar(bar_drag(rect, zone, (event.pos().x() - start.x()) / width,
                                       -(event.pos().y() - start.y()) / height))
                return True
            zone = self._zone_at(event.pos())
            if zone:
                plotter.interactor.setCursor(self.CURSORS.get(zone, Qt.SizeAllCursor))
            else:
                plotter.interactor.unsetCursor()
        elif kind == QEvent.MouseButtonRelease and drag:
            self._bar_drag = None
            return True
        return super().eventFilter(obj, event)

    def edit_colour_scale(self):
        """Window for the limits and colour map of the current colouring."""
        colouring = self.colouring_combo.currentText()
        if colouring == "Uniform":
            QMessageBox.information(self, "Colour scale",
                                    "Choose a surface colouring (displacement, strain or distance) "
                                    "first: only those have a colour bar.")
            return
        scalar = {**DISPLACEMENT_KEYS, **STRAIN_KEYS}.get(colouring, DISTANCE_SCALAR)
        clim, cmap, title = self.scale_settings(colouring, scalar)
        self._remember_bar()
        size = (self.bar_geometry.get("width", 0.05), self.bar_geometry.get("height", 0.6))
        dialog = ColourScaleDialog(self, title, clim, clim[0] < 0, size)
        if not dialog.exec_():
            return
        if dialog.reset_requested:
            self.scale_overrides.pop(colouring, None)
            self.bar_geometry = {}  # back to the default place and size
        else:
            width, height = dialog.size()
            self.bar_geometry = {**self.bar_geometry, "width": width, "height": height}
            limits, label = dialog.values()
            self.scale_overrides[colouring] = {"clim": limits, "title": label}
        self._keep_bar_geometry = True  # the typed size must not be overwritten by the old bar
        self.render()

    def _add_surface(self, result, surface, results, mode, part, colouring, show_bar, thin=False):
        """One LV surface (part: 'LV Wall' or 'LV Cavity'). thin: draw it see-through so a surface
        inside it (the cavity within the wall) can be seen."""
        mesh, scalar = surface["mesh"], surface["scalar"]
        both = len(results) == 2
        name = f"{PART_ACTOR[part]}_{result}"
        colour = PART_COLOURS[(part, result)]
        if both and mode == MODE_OVERLAID and result == "B":
            # B as a wire frame over the see-through A surface
            return self.plotter.add_mesh(mesh, color=colour, style="wireframe",
                                         line_width=1.5, name=name)
        opacity = 0.4 if (both and mode == MODE_OVERLAID) else (0.5 if thin else 1.0)
        look = dict(smooth_shading=True, show_edges=False, ambient=0.25, diffuse=0.75,
                    specular=0.4, specular_power=30, name=name)
        if scalar is None:
            return self.plotter.add_mesh(mesh, color=colour, opacity=opacity, **look)
        clim, cmap, title = self.scale_settings(colouring, scalar)
        actor = self.plotter.add_mesh(
            mesh, scalars=scalar, cmap=cmap, clim=clim, show_scalar_bar=show_bar,
            scalar_bar_args={"title": title, "vertical": True}, opacity=opacity, **look)
        if show_bar:
            self._apply_bar_geometry()  # where the user left the colour bar, or the size typed
        return actor

    def _add_rv_surfaces(self, results, shown, mode, rv_parts, geometry_source, offset, thin=False,
                         colouring=None, show_bar=False):
        """Right-ventricle surfaces (rv_parts: 'RV Wall' and/or 'RV Cavity') of every shown result
        that has one. Returns info lines."""
        self.rv_rows = []
        if not rv_parts:  # only the LV surfaces are ticked
            return []
        deformed = geometry_source == "Displacement-deformed ED"
        coloured = colouring in DISPLACEMENT_KEYS  # strain and distance colouring are LV only
        both = len(results) == 2
        lines = []
        for result in results:
            name = slot_name(self.ctx, result)
            phase = shown[result] if geometry_source == "Actual selected phase" \
                else self._rv_reference(result)
            data = self._phase(result, phase)
            rv = data.get("rv")
            if rv is None:
                lines.append(f"{name}: no right-ventricle result (Segment tab, FCN)")
                continue
            for part in rv_parts:
                wall_wanted = part == "RV Wall"
                mask = rv["wall"] if wall_wanted else rv["inner"]
                if not mask.any():
                    cavity_only = wall_wanted and rv["inner"].any()
                    lines.append(f"{name}: no {part}"
                                 f" in phase {phase + 1:02d}" + (" (this model labels the RV cavity only)"
                                 if cavity_only else ""))
                    continue
                try:
                    mesh, _ = reconstruct_sdf_mesh(
                        mask=mask, x=data["x"], y=data["y"], z=data["z"],
                        smoothing_mm=self.sdf_spin.value(),
                        mesh_iterations=self.iteration_spin.value(),
                        relaxation=self.relax_spin.value(),
                        close_ends=self.close_ends_check.isChecked())
                except Exception as error:  # noqa: BLE001 - the LV view must still render
                    lines.append(f"{name}: {part} could not be meshed: {error}")
                    continue
                scalar = None
                if deformed or coloured:
                    try:
                        vectors = self._rv_vectors(result, shown[result], geometry_source, mesh)
                    except Exception as error:  # noqa: BLE001 - say why, keep the rest of the view
                        lines.append(f"{name}: {part} displacement not available ({error})")
                        if deformed:
                            continue  # it cannot be placed without its displacement
                        vectors = None
                    if vectors is not None and coloured:
                        scalar = DISPLACEMENT_KEYS[colouring]
                        mesh[scalar] = (np.linalg.norm(vectors, axis=1) if scalar == "Displacement_Magnitude_mm"
                                        else vectors[:, "XYZ".index(scalar.split("_")[1])]).astype(np.float32)
                    if vectors is not None and deformed:  # deform after the scalars are sampled
                        mesh.points = np.asarray(mesh.points).copy() + \
                            float(self.deformation_scale_spin.value()) * vectors
                alignment = self._alignment(result)             # the same slice move as for the LV
                if alignment is not None:
                    mesh.points = apply_slice_alignment(mesh.points, alignment)
                if result == "B" and offset is not None and np.any(offset):
                    mesh.points = np.asarray(mesh.points).copy() + offset  # moves with its LV
                colour = PART_COLOURS[(part, result)]
                key = f"{PART_ACTOR[part]}_{result}"
                if scalar is not None and not (both and mode == MODE_OVERLAID and result == "B"):
                    clim, cmap, title = self.scale_settings(colouring, scalar)
                    bar = show_bar and not self.rv_rows
                    actor = self.plotter.add_mesh(
                        mesh, scalars=scalar, cmap=cmap, clim=clim, show_scalar_bar=bar,
                        scalar_bar_args={"title": title, "vertical": True},
                        opacity=0.4 if (both and mode == MODE_OVERLAID) else (0.5 if (thin and wall_wanted) else 1.0),
                        smooth_shading=True, show_edges=False, ambient=0.25, diffuse=0.75,
                        specular=0.4, specular_power=30, name=key)
                    if bar:
                        self._apply_bar_geometry()
                elif both and mode == MODE_OVERLAID and result == "B":
                    actor = self.plotter.add_mesh(mesh, color=colour, style="wireframe",
                                                  line_width=1.5, name=key)
                else:
                    opacity = 0.4 if (both and mode == MODE_OVERLAID) else \
                        (0.5 if (thin and wall_wanted) else 1.0)
                    actor = self.plotter.add_mesh(
                        mesh, color=colour, opacity=opacity,
                        smooth_shading=True, show_edges=False, ambient=0.25, diffuse=0.75,
                        specular=0.4, specular_power=30, name=key)
                self.surface_actors[key] = actor
                self.rv_rows.append((results.index(result), SURFACE_PARTS.index(part), name, part,
                                     f"{shown[result] + 1:02d}", f"{self._rv_reference(result) + 1:02d}",
                                     slice_text(mask), f"{mesh.n_points:,}", f"{mesh.n_cells:,}", "-"))
        return lines

    def _rv_vectors(self, result, shown_phase, geometry_source, mesh):
        """Displacement (mm) at the vertices of an RV mesh, like the LV: on the shown phase it is
        minus the inverse field (ED -> phase), on the ED geometry it is the forward field."""
        if geometry_source == "Actual selected phase":
            inverse, _ = sample_displacement_on_mesh(
                mesh, self._displacement(result, shown_phase, True, "rv"))
            return -inverse
        forward, _ = sample_displacement_on_mesh(
            mesh, self._displacement(result, shown_phase, False, "rv"))
        return forward

    def _result_bounds(self, result):
        """Box (xmin, xmax, ymin, ymax, zmin, zmax; patient mm) around the heart of one result in
        EVERY phase, so the axis grid stays the same while scrolling through the cycle. Found once
        per result (and cleared when the folders are rescanned)."""
        if result not in self.bounds_cache:
            low = np.full(3, np.inf)
            high = np.full(3, -np.inf)
            for phase in self.phases_by_result.get(result) or []:
                try:
                    data = self._phase(result, phase)
                except Exception:  # noqa: BLE001 - a phase that cannot be read does not matter here
                    continue
                masks = []
                if data.get("has_lv", True):
                    masks.append((data["outer"] | data["inner"], data))
                rv = data.get("rv")
                if rv is not None:
                    masks.append((rv["outer"] | rv["inner"], data))
                for mask, source in masks:
                    if not mask.any():
                        continue
                    for axis, name in enumerate("xyz"):
                        values = source[name][mask]
                        low[axis] = min(low[axis], float(values.min()))
                        high[axis] = max(high[axis], float(values.max()))
            self.bounds_cache[result] = None if not np.all(np.isfinite(low)) else (low, high)
        return self.bounds_cache[result]

    def fit_grid(self, results=(), offset=None):
        """Draw the axis grid around the heart in ALL phases (not only the phase on show), so the
        grid and the model keep their size while scrolling. B is shifted like its surface."""
        if self.plotter is None or not hasattr(self.plotter, "show_grid"):
            return
        boxes = [actor.GetBounds() for actor in self.surface_actors.values() if hasattr(actor, "GetBounds")]
        lows = [np.array([b[0], b[2], b[4]]) for b in boxes]
        highs = [np.array([b[1], b[3], b[5]]) for b in boxes]
        for result in results:
            try:
                box = self._result_bounds(result)
            except Exception as error:  # noqa: BLE001
                print("Grid bounds not found:", error)
                box = None
            if box is None:
                continue
            shift = np.asarray(offset, dtype=float) if (result == "B" and offset is not None) else 0.0
            lows.append(box[0] + shift)
            highs.append(box[1] + shift)
        if not lows:
            return
        low, high = np.min(lows, axis=0), np.max(highs, axis=0)
        bounds = (low[0], high[0], low[1], high[1], low[2], high[2])
        try:
            self.plotter.show_grid(bounds=bounds, xtitle="Patient X (mm)", ytitle="Patient Y (mm)",
                                   ztitle="Patient Z (mm)", n_xlabels=4, n_ylabels=4, n_zlabels=4)
        except Exception as error:  # noqa: BLE001 - the grid must never stop the 3D view
            print("Grid not fitted:", error)

    HEAD_TIPS = {
        "Slices": "Short-axis slices that contain this surface in the phase it is drawn from, out of all "
                  "slices in the stack. Slices without it (for example the apex or base at end-systole) "
                  "do not contribute to the surface or to the numbers calculated from it. For an LV "
                  "surface, '(LV: n)' is added when n slices hold any left-ventricle segmentation (wall "
                  "or cavity), which is the count the 2D Viewer gives.",
        "Mean (mm)": "Average distance between the two surfaces.",
        "95th percentile (mm)": "95% of the surface points are closer than this; the worst 5% are ignored.",
        "Max (mm)": "The single largest distance between the two surfaces.",
    }

    @staticmethod
    def _fill_grid(grid, blocks):
        """One grid for everything so the columns line up. blocks = [(headers, rows, first_column, text_columns)]
        where first_column is the grid column the block's first header sits in."""
        while grid.count():
            item = grid.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        row = 0
        for headers, rows, start, text_columns in blocks:
            if not rows:
                continue
            for offset, head in enumerate(headers):
                label = QLabel(head)
                label.setAlignment(Qt.AlignCenter)
                label.setStyleSheet("font-weight: bold;")
                label.setToolTip(ViewerTab.HEAD_TIPS.get(head, ""))
                grid.addWidget(label, row, start + offset)
            row += 1
            for values in rows:
                for offset, value in enumerate(values):
                    column = start + offset
                    label = QLabel(str(value))
                    label.setStyleSheet(BOX_STYLE)
                    label.setMinimumWidth(70)
                    label.setAlignment(Qt.AlignCenter)
                    grid.addWidget(label, row, column)
                row += 1
            row += 1  # blank line between blocks
        for column in range(len(INFO_HEADERS)):
            grid.setColumnStretch(column, 1)

    def show_info_tables(self):
        """Redraw the Information box from self.info_rows and self.distance_rows."""
        if getattr(self, "info_box", None) is None:
            return
        # Distance block: Surface sits under the Surface column, the three numbers under Phase..
        self._fill_grid(self.info_table, [
            (INFO_HEADERS, self.info_rows, 0, (0, 1, 2)),
            (DISTANCE_HEADERS, self.distance_rows, 1, (0,))])
        self.info_box.setVisible(bool(self.info_rows or self.distance_rows))

    def update_legend(self, surfaces, results=(), mode=0):
        """Colour key under the 3D scene for the surfaces on show (an LV surface coloured by a
        measurement is explained by its colour bar instead). Two patients: one entry each."""
        bar = getattr(self, "legend_bar", None)
        if bar is None:
            return
        entries = []
        for part in SURFACE_PARTS:
            drawn = [r for r in results if f"{PART_ACTOR[part]}_{r}" in self.surface_actors]
            measured = any(surface["scalar"] for (r, p), surface in surfaces.items() if p == part)
            if measured:
                continue
            for result in drawn:
                label = f"{part} ({slot_name(self.ctx, result)})" if len(results) == 2 else part
                entries.append((label, PART_COLOURS[(part, result)]))
        bar.set_entries(entries)

    def render(self, silent=False):
        """Build and display the mesh(es). Returns True on success."""
        if self.plotter is None or not self.phases:
            return False
        self.render_timer.stop()
        self.update_button.setEnabled(False)
        self.export_button.setEnabled(False)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        success = False

        try:
            phase = self.current_phase
            results = self.active_results()
            mode = self.result_combo.currentIndex()
            geometry_source = self.geometry_source_combo.currentText()
            colouring = self.colouring_combo.currentText()
            parts = self.selected_surfaces()
            lv_parts = [p for p in parts if p.startswith("LV")]
            rv_parts = [p for p in parts if p.startswith("RV")]
            if colouring == DISTANCE_KEY and len(results) < 2:
                raise ValueError("Colouring by the distance between results needs both slots: "
                                 "choose 'A and B side by side' or 'A and B overlaid'.")
            if colouring == DISTANCE_KEY and not same_patient(self.ctx):
                raise ValueError("Distance colouring compares two segmentations of the SAME patient. "
                                 "The two slots hold different patients (Setup tab).")

            shown = {result: self._phase_of(result, phase) for result in results}
            # a result that holds only the right ventricle has no LV surface (the RV is added below)
            lv_capable = [r for r in results if self._phase(r, shown[r]).get("has_lv", True)]
            no_wall = []  # results without a wall (cavity-only models, e.g. Rule-Based): no wall surface
            if "LV Wall" in lv_parts:
                for r in lv_capable:
                    geometry = shown[r] if geometry_source == "Actual selected phase" else self._reference(r)
                    if not self._phase(r, geometry)["myocardium"].any():
                        no_wall.append(r)
                if no_wall:
                    lv_parts = [p for p in lv_parts if p != "LV Wall"]
            lv_results = lv_capable if lv_parts else []
            surfaces = {(result, part): self._build_surface(result, shown[result], geometry_source,
                                                            colouring, part)
                        for part in lv_parts for result in lv_results}

            # Surface distance between the two results (vertex to nearest vertex of the other).
            distance_text, distance_rows = "", []
            if len(lv_results) == 2 and same_patient(self.ctx):
                for part in lv_parts:
                    mesh_a, mesh_b = surfaces[("A", part)]["mesh"], surfaces[("B", part)]["mesh"]
                    d_ab = cKDTree(np.asarray(mesh_b.points)).query(np.asarray(mesh_a.points))[0]
                    d_ba = cKDTree(np.asarray(mesh_a.points)).query(np.asarray(mesh_b.points))[0]
                    both_distances = np.concatenate([d_ab, d_ba])
                    distance_rows.append((part, f"{both_distances.mean():.2f}",
                                          f"{np.percentile(both_distances, 95):.2f}",
                                          f"{both_distances.max():.2f}"))
                    if colouring == DISTANCE_KEY:
                        mesh_a[DISTANCE_SCALAR] = d_ab.astype(np.float32)
                        mesh_b[DISTANCE_SCALAR] = d_ba.astype(np.float32)
                        surfaces[("A", part)]["scalar"] = surfaces[("B", part)]["scalar"] = DISTANCE_SCALAR

            self._remember_bar()
            self.clear_surfaces()
            # export copies at the true position; the first LV surface keeps the plain result key
            self.current_meshes, self.current_parts = {}, {}
            for (r, part), surface in surfaces.items():
                key = r if part == lv_parts[0] else f"{r}:{part}"
                self.current_meshes[key] = surface["mesh"].copy()
                self.current_parts[key] = part

            offset = None
            if len(results) == 2:
                # One fixed offset for every phase, so B only moves when its segmentation does.
                offset = self._display_offset(mode)
                if np.any(offset):
                    for (r, part), surface in surfaces.items():
                        if r == "B":
                            surface["mesh"].points = (np.asarray(surface["mesh"].points).copy() + offset)

            thin_lv = "LV Wall" in lv_parts and "LV Cavity" in lv_parts
            for index, ((result, part), surface) in enumerate(surfaces.items()):
                self.surface_actors[f"{PART_ACTOR[part]}_{result}"] = self._add_surface(
                    result, surface, results, mode, part, colouring, show_bar=(index == 0),
                    thin=thin_lv and part == "LV Wall")

            rv_lines = self._add_rv_surfaces(results, shown, mode, rv_parts, geometry_source, offset,
                                             thin="RV Wall" in rv_parts and "RV Cavity" in rv_parts,
                                             colouring=colouring, show_bar=not surfaces)
            if colouring in STRAIN_KEYS or colouring == DISTANCE_KEY:
                if rv_parts:
                    rv_lines.append("Right ventricle: shown in plain colour (strain and distance "
                                    "colouring are for the LV only)")

            self.update_legend(surfaces, results, mode)
            self.fit_grid(results, offset)

            if self.first_render:
                self.plotter.reset_camera()
                self.first_render = False
            self.plotter.render()

            def ed_text(r):
                bits = []
                if r in lv_capable:
                    bits.append(f"LV {self._reference(r) + 1:02d}")
                if self._phase(r, shown[r]).get("rv") is not None:
                    bits.append(f"RV {self._rv_reference(r) + 1:02d}")
                return f"{r}: " + ", ".join(bits) if bits else ""
            references = "; ".join(t for t in map(ed_text, results) if t) or "none"
            pair = (f"Phase {phase + 1:02d} (A) = {shown['B'] + 1:02d} (B)  ({self.phase_slider.value() + 1}/{len(self.phases)})"
                    if len(results) == 2 and shown["A"] != shown["B"] else self.phase_text(phase))
            self.phase_label.setText(pair)
            anatomical = colouring in {RADIAL_STRAIN_NAME, "Circumferential strain",
                                       "Longitudinal strain"}
            strain_mode = colouring in STRAIN_KEYS
            names = {r: slot_name(self.ctx, r) for r in results}
            lines = []      # only notices; the routine settings are no longer listed
            info_rows = []
            if not parts:
                lines.append("No surface is ticked: tick LV Wall, LV Cavity, RV Wall or RV Cavity.")
            for result in results:
                if result not in lv_capable:
                    lines.append(f"{slot_name(self.ctx, result)}: no left-ventricle result "
                                 "(right ventricle only)")
                    continue
                if result not in lv_results:
                    continue
                first = surfaces[(result, lv_parts[0])]
                stray_voxels = int(np.sum(self._phase(result, first["geometry_phase"])["stray"]))
                name = slot_name(self.ctx, result)
                for part in lv_parts:
                    surface = surfaces[(result, part)]
                    info_rows.append((results.index(result), SURFACE_PARTS.index(part), name, part,
                                      f"{shown[result] + 1:02d}", f"{surface['reference'] + 1:02d}",
                                      self.lv_slice_text(self._phase(result, surface["geometry_phase"]), part),
                                      f"{surface['mesh'].n_points:,}", f"{surface['mesh'].n_cells:,}",
                                      f"{stray_voxels:,} voxels" if stray_voxels else "none"))
            if len(results) == 2:
                different = not same_patient(self.ctx)
                lines.append({MODE_SIDE_BY_SIDE: f"{slot_name(self.ctx, 'B')} is shifted for display "
                                                 f"(axis labels belong to {slot_name(self.ctx, 'A')})"
                                                 + ("; the two patients are placed beside each other."
                                                    if different else "."),
                              MODE_OVERLAID: f"{slot_name(self.ctx, 'A')}: translucent surfaces, "
                                             f"{slot_name(self.ctx, 'B')}: wire frame"
                                             + (" (LV centres placed on top of each other; "
                                                "different patients)." if different else ".")
                              }.get(mode, ""))
            if no_wall:
                lines.append("No LV wall surface: " + ", ".join(slot_name(self.ctx, r) for r in no_wall)
                             + " has no myocardium (cavity-only model, e.g. Rule-Based). Showing the "
                             "cavity; mass, wall thickness and strain are not available.")
            lines.extend(rv_lines)
            if geometry_source == "Displacement-deformed ED":
                lines.append(f"Deformation scale: {self.deformation_scale_spin.value():.2f}x")
            self.info_label.setText("\n".join(line for line in lines if line))
            rows = sorted([*info_rows, *self.rv_rows], key=lambda row: (row[0], row[1]))
            self.info_rows = [row[2:] for row in rows]
            self.distance_rows = distance_rows
            self.show_info_tables()
            self.update_ef_plot(lv_capable, shown)
            dialog = getattr(self, "curve_dialog", None)
            if dialog is not None and dialog.isVisible() and dialog.follow_surface():
                dialog.draw()                     # the surface shown in 3D changed: follow it
            self.update_curve_cursors()
            if getattr(self, "kpi_dialog", None) is not None and self.kpi_dialog.isVisible():
                self.refresh_kpis()
            if not lv_capable:
                self.ef_label.setText("Ejection fraction needs a left-ventricle result.")
                self.ef_label.setVisible(True)
            success = True
            self.schedule_prefetch()

        except Exception as error:  # noqa: BLE001
            self._last_error = str(error)
            print("ERROR:", error)
            if self.playing:
                self.toggle_playback()
            if not silent:
                QMessageBox.critical(self, "Reconstruction error", str(error))
        finally:
            QApplication.restoreOverrideCursor()
            self.update_button.setEnabled(True)
            self.export_button.setEnabled(bool(self.current_meshes))
        return success

    # --------------------------------------------------------
    # EXPORT / PLAYBACK
    # --------------------------------------------------------

    def export_mesh(self):
        if not self.current_meshes:
            QMessageBox.warning(self, "Export", "No reconstructed mesh available.")
            return
        tag = lambda box: box.currentText().lower().replace(" ", "_").replace("-", "_")  # noqa: E731
        saved = []
        for key, mesh in self.current_meshes.items():
            result = str(key)[0]
            part = self.current_parts.get(key, "LV Wall")
            mesh_dir = Path(self._folder(result)) / "SDF_Meshes"
            mesh_dir.mkdir(parents=True, exist_ok=True)
            output_file = mesh_dir / (f"Phase_{self._phase_of(result, self.current_phase) + 1:02d}_Result_{result}_"
                                      f"{part.lower().replace(' ', '_')}_{tag(self.geometry_source_combo)}_"
                                      f"{tag(self.colouring_combo)}_SDF.vtp")
            mesh.save(str(output_file))
            saved.append(str(output_file))
        QMessageBox.information(self, "Export completed", "Mesh saved to:\n" + "\n".join(saved))

    def toggle_playback(self):
        if self.playing:
            self.play_timer.stop()
            self.playing = False
            self.play_button.setText("Play cardiac cycle")
        elif len(self.phases) > 1:
            self.play_timer.start(150)
            self.playing = True
            self.play_button.setText("Stop playback")

    def schedule_prefetch(self):
        box = getattr(self, "prefetch_check", None)
        if box is not None and box.isChecked() and not self.playing and self.plotter is not None and self.phases:
            self.prefetch_timer.start(700)          # after the picture has been quiet for a moment

    def prefetch_plan(self):
        """Surfaces of the frames that are not in the mesh cache yet, with the frames nearest to the one shown first.
        Returns (missing, frames ready, frames)."""
        results = self.active_results()
        geometry_source = self.geometry_source_combo.currentText()
        colouring = self.colouring_combo.currentText()
        parts = [p for p in self.selected_surfaces() if p.startswith("LV")]
        here = self.phase_slider.value()
        order = sorted(range(len(self.phases)), key=lambda i: (abs(i - here), i))
        missing, ready = [], 0
        for i in order:
            complete = True
            for result in results:
                shown = self._phase_of(result, self.phases[i])
                for part in parts:
                    key = self._surface_key(result, shown, geometry_source, colouring, part)
                    if key not in self.mesh_cache and key not in self._prefetch_skip:
                        missing.append((key, result, shown, part))
                        complete = False
            ready += complete
        return missing, ready, len(self.phases)

    def _prefetch_text(self, text):
        label = getattr(self, "prefetch_label", None)
        if label is not None:
            label.setText(text)
            if hasattr(label, "setVisible"):
                label.setVisible(bool(text))

    def prefetch_step(self):
        """Build one missing surface, then come back: scrolling over frames that are ready is instant."""
        if self.playing or self.render_timer.isActive() or self.plotter is None:
            return
        try:
            missing, ready, total = self.prefetch_plan()
            if not missing:
                self._prefetch_text(f"All {total} frames are ready.")
                return
            if len(self.mesh_cache) + 1 > self.MESH_CACHE_LIMIT:
                self._prefetch_text(f"{ready} of {total} frames ready (memory limit for ready frames reached).")
                return
            key, result, shown, part = missing[0]
            self._prefetch_text(f"Preparing frames: {ready} of {total} ready ...")
            try:
                self._build_surface(result, shown, self.geometry_source_combo.currentText(),
                                    self.colouring_combo.currentText(), part)
            except Exception:  # noqa: BLE001 - e.g. no wall in this frame: leave it to render(), which says why
                self._prefetch_skip.add(key)
            self.prefetch_timer.start(10)
        except Exception as error:  # noqa: BLE001 - this only prepares: it must never get in the way
            self._prefetch_text(f"Preparing frames stopped: {error}")

    def advance_phase(self):
        if not self.phases:
            return
        self.phase_slider.blockSignals(True)
        self.phase_slider.setValue((self.phase_slider.value() + 1) % len(self.phases))
        self.phase_slider.blockSignals(False)
        self.render()

    def reset_camera(self):
        if self.plotter is None:
            return
        self.plotter.reset_camera()
        self.plotter.render()

    def export_video(self):
        if self.plotter is None or not self.phases:
            QMessageBox.warning(self, "Video export", "No cardiac phases available.")
            return
        if self.playing:
            self.toggle_playback()

        output_file, _ = QFileDialog.getSaveFileName(
            self, "Export LV animation", "LV_SDF_Cardiac_Cycle.mp4", "MP4 Video (*.mp4)")
        if not output_file:
            return
        if not output_file.lower().endswith(".mp4"):
            output_file += ".mp4"

        original_index = self.phase_slider.value()
        self.video_export_button.setEnabled(False)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            import imageio.v2 as imageio
            with imageio.get_writer(output_file, fps=self.fps_spin.value(), codec="libx264",
                                    quality=8, macro_block_size=1) as writer:
                for index in range(len(self.phases)):
                    self.phase_slider.blockSignals(True)
                    self.phase_slider.setValue(index)
                    self.phase_slider.blockSignals(False)
                    if not self.render(silent=True):
                        raise RuntimeError(f"Phase {self.phases[index] + 1:02d}: {self._last_error}")
                    frame = self.plotter.screenshot(return_img=True)
                    height, width = frame.shape[:2]
                    writer.append_data(frame[:height - height % 2, :width - width % 2])
                    QApplication.processEvents()
            QMessageBox.information(self, "Video export completed",
                                    f"Video saved successfully:\n\n{output_file}")
        except Exception as error:  # noqa: BLE001
            QMessageBox.critical(self, "Video export error", str(error))
        finally:
            self.phase_slider.blockSignals(True)
            self.phase_slider.setValue(original_index)
            self.phase_slider.blockSignals(False)
            self.render(silent=True)
            QApplication.restoreOverrideCursor()
            self.video_export_button.setEnabled(True)

    def view_saved_video(self):
        video_file, _ = QFileDialog.getOpenFileName(
            self, "Open LV video", "", "MP4 Video (*.mp4);;All Files (*.*)")
        if video_file and not QDesktopServices.openUrl(QUrl.fromLocalFile(video_file)):
            QMessageBox.warning(self, "Video viewer", "Could not open the selected video.")
