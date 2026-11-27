"""
Fat Cat's Heart - 3D viewer
===================================
Signed-distance-field mesh of the myocardium, cavity or outer contour, coloured by
displacement or Green-Lagrange strain, with phase playback, VTP mesh export and MP4 export.
Reads lv_3d_grid.npz (Segment) and lv_displacement.npz (Displacement).

Needs pyvista, pyvistaqt and scikit-image (the rest of the app still works without them).

GUI: ViewerTab (loaded by Main)
"""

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

from PyQt5.QtCore import QPointF, QRectF, QTimer, QUrl, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QDesktopServices, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

# shared code: Main registers itself under this name when run as a script
from Main import (
    APP_NAME,
    DISPLACEMENT_FILENAME,
    PHASE_MATCH_MODES,
    PhaseMatcher,
    RESULT_KEYS,
    calculate_voxel_spacing,
    cavity_volumes,
    cycle_positions,
    detect_ed_phase,
    list_phases,
    load_phase,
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


RESULT_COLOURS = {"A": "cornflowerblue", "B": "orange"}  # when both results are drawn
RV_COLOURS = {"A": "gold", "B": "mediumpurple"}  # right-ventricle surface of each result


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
        self.setMouseTracking(False)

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

    def mouseMoveEvent(self, event):
        if self.curves and event.buttons() & Qt.LeftButton:
            self.frame_picked.emit(self.frame_at(event.x()))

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


class ViewerTab(QWidget):

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.plotter = None
        self.phases = []
        self.phases_by_result = {key: [] for key in RESULT_KEYS}
        self.references = {}
        self.current_meshes = {}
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
        group = QGroupBox("Reconstruction controls")
        layout = QVBoxLayout(group)

        def combo(items, label):
            layout.addWidget(QLabel(label))
            box = QComboBox()
            box.addItems(items)
            box.currentIndexChanged.connect(lambda *_: self.render())
            layout.addWidget(box)
            return box

        layout.addWidget(QLabel("Segmentation result:"))
        self.result_combo = QComboBox()
        self.result_combo.addItems([label for label, _ in RESULT_MODES])
        self.result_mode_labels = [label for label, _ in RESULT_MODES]
        self.result_combo.setToolTip(
            "Result A and B are set on the Setup tab and filled by Segment. The two-result modes "
            "show both in one scene so the models can be compared directly.")
        self.result_combo.currentIndexChanged.connect(self.result_mode_changed)
        layout.addWidget(self.result_combo)
        self.surface_combo = combo(["Myocardium", "LV cavity", "Outer LV contour"],
                                   "Surface to display:")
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

        layout.addWidget(QLabel("Cardiac phase:"))
        self.phase_label = QLabel("-")
        layout.addWidget(self.phase_label)
        self.phase_slider = QSlider(Qt.Horizontal)
        self.phase_slider.setTickPosition(QSlider.TicksBelow)
        self.phase_slider.valueChanged.connect(self.phase_slider_changed)
        layout.addWidget(self.phase_slider)

        layout.addWidget(QLabel("Match phases of two patients by:"))
        self.match_combo = QComboBox()
        for key, label in PHASE_MATCH_MODES:
            self.match_combo.addItem(label, key)
        self.match_combo.setToolTip(
            "Only used when the two slots hold different patients: the slider follows slot A and "
            "slot B shows the matching phase. ED/ES landmarks line up end diastole and end systole.")
        self.match_combo.currentIndexChanged.connect(lambda *_: self.render())
        layout.addWidget(self.match_combo)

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

        self.rv_check = QCheckBox("Show right ventricle (when segmented)")
        self.rv_check.setChecked(True)
        self.rv_check.setToolTip(
            "Adds the right-ventricle surface from the Segment tab (FCN) for the chosen 'Surface to "
            "display' (wall, cavity or outer contour). It is drawn from the actual phase without "
            "displacement or strain, and is not exported.")
        self.rv_check.stateChanged.connect(lambda *_: self.render())
        layout.addWidget(self.rv_check)

        self.ef_check = QCheckBox("Show ejection-fraction plot")
        self.ef_check.setChecked(True)
        self.ef_check.stateChanged.connect(lambda *_: self.ef_panel.setVisible(self.ef_check.isChecked()))
        layout.addWidget(self.ef_check)

        def button(text, slot):
            b = QPushButton(text)
            b.clicked.connect(lambda *_: slot())
            layout.addWidget(b)
            return b

        self.update_button = button("Update reconstruction", self.render)
        self.export_button = button("Export current mesh", self.export_mesh)
        self.play_button = button("Play cardiac cycle", self.toggle_playback)
        self.video_export_button = button("Export cardiac cycle as MP4", self.export_video)
        button("View saved video", self.view_saved_video)

        layout.addWidget(QLabel("Video frame rate (FPS):"))
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(15)
        layout.addWidget(self.fps_spin)

        button("Reset camera", self.reset_camera)
        button("Reload data from disk", self.refresh)

        self.info_label = QLabel("Open this tab after segmenting (and computing displacement).")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(group)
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
        self.ef_panel.setMaximumHeight(330)
        self.plot_area.addWidget(self.ef_panel)
        outer.addLayout(self.plot_area, 4)

    def update_mode_labels(self):
        """Show the slot names (Setup tab) in the display-mode list."""
        a, b = slot_name(self.ctx, "A"), slot_name(self.ctx, "B")
        labels = (a, b, f"{a} and {b} side by side", f"{a} and {b} overlaid")
        for index, text in enumerate(labels):
            self.result_combo.setItemText(index, text)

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
            plotter.add_axes()
            plotter.show_grid(xlabel="Patient X (mm)", ylabel="Patient Y (mm)",
                              zlabel="Patient Z (mm)")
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
        if result == "A" or not self._different() or len(self.active_results()) < 2:
            return phase
        return self.matcher.partner(self.match_combo.currentData(), phase,
                                    self.phases_by_result["A"], self.phases_by_result["B"])

    def _phase(self, result, phase):
        return cached(self.phase_cache, (result, phase),
                      lambda: load_phase(self._folder(result), phase), 6)

    def _displacement(self, result, phase, inverse):
        return cached(self.disp_cache, (result, phase, inverse),
                      lambda: self.load_displacement(result, phase, inverse), 4)

    def _strain_fields(self, result, phase):
        def compute():
            forward = self._displacement(result, phase, False)
            return calculate_anatomical_strain_fields(
                forward, self._phase(result, self._reference(result)), displacement_sign=1.0)
        return cached(self.strain_cache, (result, phase), compute, 3)

    def load_displacement(self, result, phase_index, inverse=False):
        """Forward (ED->phase) or inverse (phase->ED) displacement data of one result."""
        path = Path(self._folder(result)) / f"Phase_{phase_index:02d}" / DISPLACEMENT_FILENAME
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

        reference = self._reference(result)
        if stored_reference is not None and stored_reference != reference:
            raise ValueError(
                f"{path.name} was calculated relative to phase {stored_reference:02d}, but the "
                f"viewer reference of result {result} is {reference:02d}. Re-run Displacement.")
        if field.ndim != 4 or field.shape[-1] != 3:
            raise ValueError(f"Expected displacement array (z,y,x,3), got {field.shape}")
        return {"field": field, "spacing": spacing, "direction": direction, "origin": origin}

    def _side_by_side_shift(self):
        """Sideways offset (mm, patient x) that puts B just beside A, the same for every phase."""
        lows, highs = [], []
        for result in ("A", "B"):
            phase = self._phase(result, self._reference(result))
            xs = phase["x"][phase["outer"]]
            if xs.size == 0:
                xs = phase["x"]
            lows.append(float(np.min(xs)))
            highs.append(float(np.max(xs)))
        return max(highs) - min(lows) + SIDE_BY_SIDE_GAP_MM

    def _centroid(self, result):
        """Centre (patient mm) of a result's outer LV at its ED reference phase."""
        phase = self._phase(result, self._reference(result))
        mask = phase["outer"]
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
            xs = phase["x"][phase["outer"]] if phase["outer"].any() else phase["x"]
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
            self.match_combo.setEnabled(len(results) == 2 and self._different())
        if not self.phases:
            self.clear_surfaces()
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

    def refresh(self):
        """(Re)scan both result folders."""
        if self.plotter is None or not self._initialised:
            return
        self.play_timer.stop()
        self.playing = False
        self.play_button.setText("Play cardiac cycle")
        for cache in (self.phase_cache, self.disp_cache, self.strain_cache):
            cache.clear()
        self.matcher.clear()
        self.volume_cache = {}
        self.references = {}

        wanted = self.phases[self.phase_slider.value()] if self.phases else DEFAULT_PHASE
        for result in RESULT_KEYS:
            folder = Path(self._folder(result))
            self.phases_by_result[result] = list_phases(folder) if folder.is_dir() else []
        self.first_render = True
        if self.compute_phases(wanted):
            self.render()

    def result_mode_changed(self, *_):
        if self.plotter is None or not self._initialised:
            return
        current = self.phases[self.phase_slider.value()] if self.phases else DEFAULT_PHASE
        self.first_render = True
        if self.compute_phases(current):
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
        self.ef_label.setText("\n".join(lines))
        self._sync_ef_slider()

    def select_mask(self, phase_data):
        selection = self.surface_combo.currentText()
        if selection == "Myocardium":
            return phase_data["myocardium"]
        if selection == "LV cavity":
            return phase_data["inner"]
        return phase_data["outer"]

    def _build_surface(self, result, phase, geometry_source, colouring):
        """Mesh of one result for the selected phase, with displacement/strain scalars."""
        reference = self._reference(result)
        strain_mode = colouring in STRAIN_KEYS
        geometry_phase = phase if geometry_source == "Actual selected phase" else reference
        phase_data = self._phase(result, geometry_phase)
        mesh, spacing = reconstruct_sdf_mesh(
            mask=self.select_mask(phase_data),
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

    def _add_surface(self, result, surface, results, mode, selected_surface, colouring, show_bar):
        mesh, scalar = surface["mesh"], surface["scalar"]
        both = len(results) == 2
        name = f"lv_surface_{result}"
        if both and mode == MODE_OVERLAID and result == "B":
            # B as a wire frame over the translucent A surface
            return self.plotter.add_mesh(mesh, color=RESULT_COLOURS["B"], style="wireframe",
                                         line_width=1.5, name=name)
        opacity = 0.4 if (both and mode == MODE_OVERLAID) else 1.0
        look = dict(smooth_shading=True, show_edges=False, ambient=0.25, diffuse=0.75,
                    specular=0.4, specular_power=30, name=name)
        if scalar is None:
            colour = RESULT_COLOURS[result] if both else {
                "Myocardium": "salmon", "LV cavity": "mediumseagreen",
                "Outer LV contour": "cornflowerblue"}.get(selected_surface, "salmon")
            return self.plotter.add_mesh(mesh, color=colour, opacity=opacity, **look)
        clim, cmap, title = self.colour_settings(colouring, scalar)
        return self.plotter.add_mesh(
            mesh, scalars=scalar, cmap=cmap, clim=clim, show_scalar_bar=show_bar,
            scalar_bar_args={"title": title, "vertical": True}, opacity=opacity, **look)

    def _add_rv_surfaces(self, results, shown, mode, selected_surface, geometry_source, offset):
        """Right-ventricle surface of every shown result that has one. Returns info lines."""
        if getattr(self, "rv_check", None) is None or not self.rv_check.isChecked():
            return []
        if geometry_source == "Displacement-deformed ED":
            return ["Right ventricle: not shown (displacement is computed for the LV only)"]
        both = len(results) == 2
        lines = []
        for result in results:
            name = slot_name(self.ctx, result)
            phase = shown[result] if geometry_source == "Actual selected phase" \
                else self._reference(result)
            data = self._phase(result, phase)
            rv = data.get("rv")
            if rv is None:
                lines.append(f"{name}: no right-ventricle result (Segment tab, FCN)")
                continue
            mask = {"Myocardium": rv["wall"], "LV cavity": rv["inner"]}.get(selected_surface,
                                                                              rv["outer"])
            if not mask.any():
                lines.append(f"{name}: no right-ventricle {'wall' if selected_surface == 'Myocardium' and rv['inner'].any() else 'mask'}"
                             f" in phase {phase:02d}" + (" (this model labels the RV cavity only)"
                             if selected_surface == "Myocardium" and rv["inner"].any() else ""))
                continue
            try:
                mesh, _ = reconstruct_sdf_mesh(
                    mask=mask, x=data["x"], y=data["y"], z=data["z"],
                    smoothing_mm=self.sdf_spin.value(),
                    mesh_iterations=self.iteration_spin.value(),
                    relaxation=self.relax_spin.value(),
                    close_ends=self.close_ends_check.isChecked())
            except Exception as error:  # noqa: BLE001 - the LV view must still render
                lines.append(f"{name}: right ventricle could not be meshed: {error}")
                continue
            if result == "B" and offset is not None and np.any(offset):
                mesh.points = np.asarray(mesh.points).copy() + offset  # moves with its LV
            colour = RV_COLOURS[result] if both else "gold"
            key = f"rv_{result}"
            if both and mode == MODE_OVERLAID and result == "B":
                actor = self.plotter.add_mesh(mesh, color=colour, style="wireframe",
                                              line_width=1.5, name=key)
            else:
                actor = self.plotter.add_mesh(
                    mesh, color=colour, opacity=0.4 if (both and mode == MODE_OVERLAID) else 1.0,
                    smooth_shading=True, show_edges=False, ambient=0.25, diffuse=0.75,
                    specular=0.4, specular_power=30, name=key)
            self.surface_actors[key] = actor
            lines.append(f"{name}: right ventricle {mesh.n_points:,} points, phase {phase:02d}")
        return lines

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
            selected_surface = self.surface_combo.currentText()
            if colouring == DISTANCE_KEY and len(results) < 2:
                raise ValueError("Colouring by the distance between results needs both slots: "
                                 "choose 'A and B side by side' or 'A and B overlaid'.")
            if colouring == DISTANCE_KEY and not same_patient(self.ctx):
                raise ValueError("Distance colouring compares two segmentations of the SAME patient. "
                                 "The two slots hold different patients (Setup tab).")

            shown = {result: self._phase_of(result, phase) for result in results}
            surfaces = {result: self._build_surface(result, shown[result], geometry_source, colouring)
                        for result in results}

            # Surface distance between the two results (vertex to nearest vertex of the other).
            distance_text = ""
            if len(results) == 2 and same_patient(self.ctx):
                mesh_a, mesh_b = surfaces["A"]["mesh"], surfaces["B"]["mesh"]
                d_ab = cKDTree(np.asarray(mesh_b.points)).query(np.asarray(mesh_a.points))[0]
                d_ba = cKDTree(np.asarray(mesh_a.points)).query(np.asarray(mesh_b.points))[0]
                both_distances = np.concatenate([d_ab, d_ba])
                distance_text = (f"\nSurface distance A<->B: mean {both_distances.mean():.2f} mm, "
                                 f"95th percentile {np.percentile(both_distances, 95):.2f} mm, "
                                 f"max {both_distances.max():.2f} mm")
                if colouring == DISTANCE_KEY:
                    mesh_a[DISTANCE_SCALAR] = d_ab.astype(np.float32)
                    mesh_b[DISTANCE_SCALAR] = d_ba.astype(np.float32)
                    surfaces["A"]["scalar"] = surfaces["B"]["scalar"] = DISTANCE_SCALAR

            self.clear_surfaces()
            self.current_meshes = {r: s["mesh"].copy() for r, s in surfaces.items()}  # true position

            offset = None
            if len(results) == 2:
                # One fixed offset for every phase, so B only moves when its segmentation does.
                offset = self._display_offset(mode)
                if np.any(offset):
                    surfaces["B"]["mesh"].points = (np.asarray(surfaces["B"]["mesh"].points).copy()
                                                    + offset)

            for index, result in enumerate(results):
                self.surface_actors[result] = self._add_surface(
                    result, surfaces[result], results, mode, selected_surface, colouring,
                    show_bar=(index == 0))

            rv_lines = self._add_rv_surfaces(results, shown, mode, selected_surface,
                                             geometry_source, offset)

            if self.first_render:
                self.plotter.reset_camera()
                self.first_render = False
            self.plotter.render()

            references = ", ".join(f"{r} {surfaces[r]['reference']:02d}" for r in results)
            pair = (f"Phase {phase:02d} (A) = {shown['B']:02d} (B)"
                    if len(results) == 2 and shown["A"] != shown["B"] else f"Phase {phase:02d}")
            self.phase_label.setText(f"{pair}  |  ED reference: {references}")
            anatomical = colouring in {"Radial strain", "Circumferential strain",
                                       "Longitudinal strain"}
            strain_mode = colouring in STRAIN_KEYS
            names = {r: slot_name(self.ctx, r) for r in results}
            lines = [f"Open ends: {'closed with flat caps' if self.close_ends_check.isChecked() else 'left open'}",
                     (f"Selected phase: {phase:02d}" if len(results) < 2 or shown["A"] == shown["B"]
                      else f"Matched phases: {slot_name(self.ctx, 'A')} {shown['A']:02d} = "
                           f"{slot_name(self.ctx, 'B')} {shown['B']:02d}"),
                     f"ED reference: {references}",
                     f"Display: {RESULT_MODES[mode][0]}",
                     f"Geometry source: {geometry_source}",
                     f"Surface: {selected_surface}",
                     f"Colouring: {colouring}"]
            if strain_mode:
                lines.append("Strain measure: Green-Lagrange; " + (
                    "anatomical components use ED LV centreline" if anatomical
                    else "components use patient axes"))
            for result in results:
                surface = surfaces[result]
                stray_voxels = int(np.sum(self._phase(result, surface["geometry_phase"])["stray"]))
                name = slot_name(self.ctx, result)
                lines.append((f"{name}: non-LV masks left out: {stray_voxels:,} voxels"
                              if stray_voxels else f"{name}: no non-LV masks"))
                lines.append(f"{name}: {surface['mesh'].n_points:,} points, "
                             f"{surface['mesh'].n_cells:,} triangles, geometry phase "
                             f"{surface['geometry_phase']:02d}, voxel spacing (mm) "
                             f"{tuple(round(v, 3) for v in surface['spacing'])}")
            if len(results) == 2:
                different = not same_patient(self.ctx)
                lines.append({MODE_SIDE_BY_SIDE: f"{slot_name(self.ctx, 'B')} is shifted for display "
                                                 f"(axis labels belong to {slot_name(self.ctx, 'A')})"
                                                 + ("; the two patients are placed beside each other."
                                                    if different else "."),
                              MODE_OVERLAID: f"{slot_name(self.ctx, 'A')}: translucent blue surface, "
                                             f"{slot_name(self.ctx, 'B')}: orange wire frame"
                                             + (" (LV centres placed on top of each other; "
                                                "different patients)." if different else ".")
                              }.get(mode, ""))
                if different:
                    lines.append("Different patients: phases are matched by phase number, not by "
                                 "time in the cardiac cycle.")
            lines.extend(rv_lines)
            if geometry_source == "Displacement-deformed ED":
                lines.append(f"Deformation scale: {self.deformation_scale_spin.value():.2f}x")
            self.info_label.setText("\n".join(line for line in lines if line) + distance_text)
            self.update_ef_plot(results, shown)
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
        for result, mesh in self.current_meshes.items():
            mesh_dir = Path(self._folder(result)) / "SDF_Meshes"
            mesh_dir.mkdir(parents=True, exist_ok=True)
            output_file = mesh_dir / (f"Phase_{self._phase_of(result, self.current_phase):02d}_Result_{result}_"
                                      f"{tag(self.surface_combo)}_{tag(self.geometry_source_combo)}_"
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
