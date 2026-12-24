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


def calculate_anatomical_strain_fields(displacement_data, ed_phase_data,
                                       displacement_sign=1.0,
                                       smoothing_sigma=0.75):
    """Calculate LV radial, circumferential and longitudinal Green-Lagrange strain.

    The ED cavity centerline defines the local long axis. Radial points from
    the cavity centerline toward the myocardium, after removing its longitudinal
    component. Circumferential is the orthogonal in-plane direction. The
    tensor is projected into this local orthonormal basis at every ED voxel.
    """
    tensor, principal, jacobian = calculate_strain_tensor(
        displacement_data, displacement_sign, smoothing_sigma
    )
    centers, long_axis = _lv_centerline_from_cavity(ed_phase_data)
    x = np.asarray(ed_phase_data["x"], dtype=np.float32)
    y = np.asarray(ed_phase_data["y"], dtype=np.float32)
    z = np.asarray(ed_phase_data["z"], dtype=np.float32)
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
        return [(float(f), str(f)) for f in frames[::step]]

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


STRAIN_KEYS = {
    "Maximum principal strain": "Strain_MaxPrincipal_pct",
    "Minimum principal strain": "Strain_MinPrincipal_pct",
    "Strain patient X": "Strain_PatientX_pct",
    "Strain patient Y": "Strain_PatientY_pct",
    "Strain patient Z": "Strain_PatientZ_pct",
    "Volumetric strain": "Strain_Volumetric_pct",
    "Radial strain": "Strain_Radial_pct",
    "Circumferential strain": "Strain_Circumferential_pct",
    "Longitudinal strain": "Strain_Longitudinal_pct",
}


DISPLACEMENT_KEYS = {
    "Displacement magnitude": "Displacement_Magnitude_mm",
    "Displacement X": "Displacement_X_mm",
    "Displacement Y": "Displacement_Y_mm",
    "Displacement Z": "Displacement_Z_mm",
}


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


INFO_HEADERS = ("Patient", "Surface", "Phase", "ED reference", "Points", "Triangles", "Non-LV masks")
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
                    text += f"  (frame {frame:02d})"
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


class ColourScaleDialog(QDialog):
    """Limits and colour map of the colour bar."""

    COLOUR_MAPS = ("turbo", "coolwarm", "viridis", "plasma", "inferno", "magma", "cividis", "jet",
                   "rainbow", "seismic", "RdBu_r", "Spectral_r", "hot", "gray")

    def __init__(self, parent, title, limits, cmap, size=(0.05, 0.6)):
        super().__init__(parent)
        self.setWindowTitle("Colour scale")
        layout = QVBoxLayout(self)
        self.title_edit = QLineEdit(title)  # the label shown next to the colour bar
        self.low, self.high = QDoubleSpinBox(), QDoubleSpinBox()
        for spin, value in ((self.low, limits[0]), (self.high, limits[1])):
            spin.setRange(-1e9, 1e9)
            spin.setDecimals(3)
            spin.setValue(float(value))
        self.bar_width, self.bar_height = QDoubleSpinBox(), QDoubleSpinBox()  # size of the bar, % of the window
        for spin, value, (low, high) in ((self.bar_width, size[0], (1, 40)), (self.bar_height, size[1], (5, 95))):
            spin.setRange(low, high)
            spin.setDecimals(1)
            spin.setSuffix(" %")
            spin.setValue(round(float(value) * 100, 1))
        self.cmap_combo = QComboBox()
        names = list(self.COLOUR_MAPS)
        if cmap not in names:
            names.insert(0, cmap)
        self.cmap_combo.addItems(names)
        self.cmap_combo.setCurrentText(cmap)
        for caption, widget in (("Label", self.title_edit), ("Lower limit", self.low),
                                ("Upper limit", self.high), ("Bar width", self.bar_width),
                                ("Bar height", self.bar_height),
                                ("Colour map", self.cmap_combo)):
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
        lo, hi = float(self.low.value()), float(self.high.value())
        return (min(lo, hi), max(lo, hi)), self.cmap_combo.currentText(), self.title_edit.text().strip()

    def size(self):
        """Width and height of the colour bar as fractions of the 3D window."""
        return self.bar_width.value() / 100.0, self.bar_height.value() / 100.0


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
        self.mesh_cache = OrderedDict()  # finished surfaces, so scrubbing back over seen phases is quick

        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.advance_phase)
        self.render_timer = QTimer(self)  # debounce while dragging the slider
        self.render_timer.setSingleShot(True)
        self.render_timer.setInterval(120)
        self.render_timer.timeout.connect(lambda: self.render())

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
        group2 = QGroupBox("Display Options")  # second orange box
        group2.setObjectName("orangeBox")
        group2.setProperty("taskBox", True)
        display = QVBoxLayout(group2)
        group3 = QGroupBox("Export Options")  # third orange box
        group3.setObjectName("orangeBox")
        group3.setProperty("taskBox", True)
        export = QVBoxLayout(group3)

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
        for part in SURFACE_PARTS:
            box = QCheckBox(part)
            box.setChecked(part == "LV Wall")
            box.setToolTip(f"Show the {part} surface. Any combination can be on; "
                           f"colour: {PART_COLOUR_NAMES[part]}.")
            box.stateChanged.connect(lambda *_: self.render())
            self.surface_checks[part] = box
            layout.addWidget(box)
        self.geometry_source_combo = combo(
            ["Actual selected phase", "ED reference", "Displacement-deformed ED"],
            "Geometry source:")
        self.colouring_combo = combo(
            ["Uniform", DISTANCE_KEY, *DISPLACEMENT_KEYS.keys(), *STRAIN_KEYS.keys()],
            "Surface colouring:")

        layout.addWidget(QLabel("Deformation scale (deformed ED only):"))
        self.deformation_scale_spin = QDoubleSpinBox()
        self.deformation_scale_spin.setRange(0.0, 5.0)
        self.deformation_scale_spin.setSingleStep(0.1)
        self.deformation_scale_spin.setDecimals(2)
        self.deformation_scale_spin.setValue(1.0)
        self.deformation_scale_spin.setSuffix(" x")
        self.deformation_scale_spin.setToolTip(
            "1.0 applies the calculated physical displacement; larger values exaggerate motion.")
        self.deformation_scale_spin.valueChanged.connect(lambda *_: self.render())
        layout.addWidget(self.deformation_scale_spin)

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

        layout.addWidget(QLabel("SDF Gaussian smoothing (mm):"))
        self.sdf_spin = QDoubleSpinBox()
        self.sdf_spin.setRange(0.0, 3.0)
        self.sdf_spin.setSingleStep(0.1)
        self.sdf_spin.setDecimals(2)
        self.sdf_spin.setValue(DEFAULT_SDF_SMOOTHING_MM)
        layout.addWidget(self.sdf_spin)

        layout.addWidget(QLabel("Additional mesh smoothing iterations:"))
        self.iteration_spin = QSpinBox()
        self.iteration_spin.setRange(0, 100)
        self.iteration_spin.setValue(DEFAULT_MESH_ITERATIONS)
        layout.addWidget(self.iteration_spin)

        layout.addWidget(QLabel("Mesh relaxation factor:"))
        self.relax_spin = QDoubleSpinBox()
        self.relax_spin.setRange(0.001, 0.2)
        self.relax_spin.setDecimals(3)
        self.relax_spin.setSingleStep(0.005)
        self.relax_spin.setValue(DEFAULT_RELAXATION)
        layout.addWidget(self.relax_spin)

        self.close_ends_check = QCheckBox("Close open ends (flat caps)")
        self.close_ends_check.setChecked(True)
        self.close_ends_check.setToolTip(
            "A mask that reaches the first or last slice leaves the mesh open there. Ticked: add a "
            "flat cap half a slice beyond that slice. The cap is artificial, so colours and strain "
            "next to it are less reliable. Unticked: show the surface exactly as segmented.")
        self.close_ends_check.stateChanged.connect(lambda *_: self.render())
        layout.addWidget(self.close_ends_check)


        def button(text, slot, box=None):
            b = QPushButton(text)
            b.clicked.connect(lambda *_: slot())
            (layout if box is None else box).addWidget(b)  # not "box or layout": an empty layout counts as False
            return b

        self.update_button = button("Update reconstruction", self.render)
        button("Reload data from disk", self.refresh)
        self.export_button = button("Export current mesh", self.export_mesh, export)
        self.play_button = button("Play cardiac cycle", self.toggle_playback, display)
        button("Reset camera", self.reset_camera, display)
        button("Colour scale options", self.edit_colour_scale, display)  # or double-click the colour bar

        export.addWidget(QLabel("Video frame rate (FPS):"))
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(15)
        export.addWidget(self.fps_spin)
        self.video_export_button = button("Export cardiac cycle as MP4", self.export_video, export)
        button("View saved video", self.view_saved_video, export)

        self.info_label = QLabel("Open this tab after segmenting (and computing displacement).")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        panel = QWidget()  # both orange boxes, one above the other
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(group)
        panel_layout.addWidget(group2)
        panel_layout.addWidget(group3)
        panel_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(330)
        scroll.setMaximumWidth(380)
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
        self.scale_overrides = {}  # colouring -> {'clim': (low, high), 'cmap': name}, set by double click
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

    def showEvent(self, event):
        super().showEvent(event)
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

    def _phase(self, result, phase):
        return cached(self.phase_cache, (result, phase),
                      lambda: load_phase(self._folder(result), phase), 6)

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
                path = Path(self._folder(result)) / f"Phase_{phase:02d}" / RV_DISPLACEMENT_FILENAME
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
        path = Path(self._folder(result)) / f"Phase_{phase_index:02d}" / filename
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
                f"{path.name} was calculated relative to phase {stored_reference:02d}, but the "
                f"viewer reference of result {result} is {reference:02d}. Re-run Displacement.")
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
        self.phase_label.setText(f"Phase {start:02d}")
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
        for cache in (self.phase_cache, self.disp_cache, self.strain_cache, self.mesh_cache):
            cache.clear()
        self.matcher.clear()
        self.volume_cache = {}
        self.bounds_cache = {}
        self.references = {}

        wanted = self.phases[self.phase_slider.value()] if self.phases else DEFAULT_PHASE
        for result in RESULT_KEYS:
            folder = Path(self._folder(result))
            self.phases_by_result[result] = list_phases(folder) if folder.is_dir() else []
        self.first_render = True
        if self.compute_phases(wanted):
            self.choose_surfaces()
            self.render()

    def result_mode_changed(self, *_):
        if self.plotter is None or not self._initialised:
            return
        current = self.phases[self.phase_slider.value()] if self.phases else DEFAULT_PHASE
        self.first_render = True
        if self.compute_phases(current):
            self.choose_surfaces()
            self.render()

    # --------------------------------------------------------
    # RENDER
    # --------------------------------------------------------

    def phase_slider_changed(self, _value):
        if self.phases:
            self.phase_label.setText(f"Phase {self.current_phase:02d}")
            self._sync_ef_slider()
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
                lines.append(f"{names[result]}: EDV {edv / 1000.0:.1f} mL (frame {phases[ed_index]:02d}), "
                             f"ESV {esv / 1000.0:.1f} mL (frame {phases[es_index]:02d}), overall EF "
                             f"{overall:.1f} %  |  this frame {shown[result]:02d}: {now:.1f} %")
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

    def select_mask(self, phase_data, selection="LV Wall"):
        if selection == "LV Wall":
            return phase_data["myocardium"]
        if selection == "LV Cavity":
            return phase_data["inner"]
        return phase_data["outer"]

    MESH_CACHE_LIMIT = 150  # finished surfaces kept (about 3 results x 50 phases)

    def _build_surface(self, result, phase, geometry_source, colouring, part="LV Wall"):
        """Mesh of one result for the selected phase, with displacement/strain scalars.

        Finished surfaces are remembered (keyed by everything that shapes them), so going back to
        a phase that was already shown does not mesh it again. The caller gets a copy, because it
        moves and colours the mesh afterwards."""
        key = (result, phase, geometry_source, colouring, part,
               self.sdf_spin.value(), self.iteration_spin.value(), self.relax_spin.value(),
               self.close_ends_check.isChecked(),
               self.deformation_scale_spin.value() if geometry_source == "Displacement-deformed ED" else None)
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
            mask=self.select_mask(phase_data, part),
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

        return {"mesh": mesh, "spacing": spacing, "scalar": scalar_name,
                "geometry_phase": geometry_phase, "reference": reference}

    @staticmethod
    def colour_settings(colouring, scalar_name):
        if colouring == DISTANCE_KEY:
            return DISTANCE_CLIM_MM, "turbo", "Distance to the other result (mm)"
        if colouring in STRAIN_KEYS:
            clim = (-50.0, 50.0) if colouring == "Volumetric strain" else (-30.0, 30.0)
            return clim, "coolwarm", f"{colouring} (%)"
        if scalar_name == "Displacement_Magnitude_mm":
            return DISPLACEMENT_CLIM_MM, "turbo", "ED-to-phase displacement (mm)"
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
        """colour_settings() with the limits / colour map the user typed after a double click."""
        clim, cmap, title = self.colour_settings(colouring, scalar_name)
        custom = getattr(self, "scale_overrides", {}).get(colouring, {})
        return custom.get("clim", clim), custom.get("cmap", cmap), custom.get("title") or title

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
        dialog = ColourScaleDialog(self, title, clim, cmap, size)
        if not dialog.exec_():
            return
        if dialog.reset_requested:
            self.scale_overrides.pop(colouring, None)
            self.bar_geometry = {}  # back to the default place and size
        else:
            width, height = dialog.size()
            self.bar_geometry = {**self.bar_geometry, "width": width, "height": height}
            limits, name, label = dialog.values()
            self.scale_overrides[colouring] = {"clim": limits, "cmap": name, "title": label}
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
                                 f" in phase {phase:02d}" + (" (this model labels the RV cavity only)"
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
                                     f"{shown[result]:02d}", f"{self._rv_reference(result):02d}",
                                     f"{mesh.n_points:,}", f"{mesh.n_cells:,}", "-"))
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
                    bits.append(f"LV {self._reference(r):02d}")
                if self._phase(r, shown[r]).get("rv") is not None:
                    bits.append(f"RV {self._rv_reference(r):02d}")
                return f"{r}: " + ", ".join(bits) if bits else ""
            references = "; ".join(t for t in map(ed_text, results) if t) or "none"
            pair = (f"Phase {phase:02d} (A) = {shown['B']:02d} (B)"
                    if len(results) == 2 and shown["A"] != shown["B"] else f"Phase {phase:02d}")
            self.phase_label.setText(pair)
            anatomical = colouring in {"Radial strain", "Circumferential strain",
                                       "Longitudinal strain"}
            strain_mode = colouring in STRAIN_KEYS
            names = {r: slot_name(self.ctx, r) for r in results}
            lines = [f"Open ends: {'closed with flat caps' if self.close_ends_check.isChecked() else 'left open'}",
                     f"Display: {RESULT_MODES[mode][0]}",
                     f"Geometry source: {geometry_source}",
                     "Surfaces: " + (", ".join(parts) if parts else "none ticked"),
                     f"Colouring: {colouring}"]
            if strain_mode:
                lines.append("Strain measure: Green-Lagrange; " + (
                    "anatomical components use ED LV centreline" if anatomical
                    else "components use patient axes"))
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
                lines.append(f"{name}: voxel spacing (mm) "
                             f"{tuple(round(v, 3) for v in first['spacing'])}")
                for part in lv_parts:
                    surface = surfaces[(result, part)]
                    info_rows.append((results.index(result), SURFACE_PARTS.index(part), name, part,
                                      f"{shown[result]:02d}", f"{surface['reference']:02d}",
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
                lines.append("Phases matched by: " + self.match_combo.currentText())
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
            if getattr(self, "kpi_dialog", None) is not None and self.kpi_dialog.isVisible():
                self.refresh_kpis()
            if not lv_capable:
                self.ef_label.setText("Ejection fraction needs a left-ventricle result.")
                self.ef_label.setVisible(True)
            success = True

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
            output_file = mesh_dir / (f"Phase_{self._phase_of(result, self.current_phase):02d}_Result_{result}_"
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
                        raise RuntimeError(f"Phase {self.phases[index]:02d}: {self._last_error}")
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
