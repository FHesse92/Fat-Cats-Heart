"""
Fat Cat's Heart - STEP 5: 3D viewer
===================================
Signed-distance-field mesh of the myocardium, cavity or outer contour, coloured by
displacement or Green-Lagrange strain, with phase playback, VTP mesh export and MP4 export.
Reads lv_3d_grid.npz (step 2) and lv_displacement.npz (step 4).

Needs pyvista, pyvistaqt and scikit-image (the rest of the app still works without them).

GUI: ViewerTab (loaded by FatCats_Main)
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

from PyQt5.QtCore import QTimer, QUrl, Qt
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QApplication,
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

# shared code: FatCats_Main registers itself under this name when run as a script
from FatCats_Main import (
    APP_NAME,
    DISPLACEMENT_FILENAME,
    RESULT_KEYS,
    calculate_voxel_spacing,
    detect_ed_phase,
    list_phases,
    load_phase,
    shared_phases,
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


def reconstruct_sdf_mesh(
    mask,
    x,
    y,
    z,
    smoothing_mm,
    mesh_iterations,
    relaxation
):

    spacing = calculate_voxel_spacing(
        x, y, z
    )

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
        self.result_combo.setToolTip(
            "Result A and B are set on the Setup tab and filled by step 2. The two-result modes "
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
        outer.addLayout(self.plot_area, 4)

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
            plotter.show_grid(xtitle="Patient X (mm)", ytitle="Patient Y (mm)",
                              ztitle="Patient Z (mm)")
            self.plot_area.removeWidget(self.plot_placeholder)
            self.plot_placeholder.deleteLater()
            self.plot_area.addWidget(plotter.interactor)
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
        """ED phase of one result (stored by step 4, else detected from the cavity volumes)."""
        if result not in self.references:
            phases = self.phases_by_result.get(result) or []
            if not phases:
                raise ValueError(f"Result {result} has no segmented phases.")
            folder = self._folder(result)
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                reference = stored_reference_phase(folder, phases)
                if reference is None or reference not in phases:
                    reference = detect_ed_phase(folder, phases)[0]
            except Exception as error:  # noqa: BLE001
                reference = phases[0]
                QMessageBox.warning(self, APP_NAME,
                                    f"Could not detect the ED phase of result {result}: {error}")
            finally:
                QApplication.restoreOverrideCursor()
            self.references[result] = reference
        return self.references[result]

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
                "Run step 4 (Displacement) for that result first.")

        with np.load(path, allow_pickle=False) as data:
            stored_reference = int(data["reference_phase"]) if "reference_phase" in data else None
            prefix = "inverse_" if inverse else ""
            required = (f"{prefix}displacement", f"{prefix}spacing",
                        f"{prefix}direction", f"{prefix}origin")
            missing = [k for k in required if k not in data]
            if missing:
                raise KeyError(
                    f"{path.name} does not contain {'inverse ' if inverse else ''}displacement "
                    f"arrays: {missing}. Re-run step 4"
                    + (" with 'Also compute inverse fields' ticked." if inverse else "."))
            field = data[f"{prefix}displacement"].astype(np.float32)
            spacing = data[f"{prefix}spacing"].astype(np.float64)
            direction = data[f"{prefix}direction"].astype(np.float64).reshape(3, 3)
            origin = data[f"{prefix}origin"].astype(np.float64)

        reference = self._reference(result)
        if stored_reference is not None and stored_reference != reference:
            raise ValueError(
                f"{path.name} was calculated relative to phase {stored_reference:02d}, but the "
                f"viewer reference of result {result} is {reference:02d}. Re-run step 4.")
        if field.ndim != 4 or field.shape[-1] != 3:
            raise ValueError(f"Expected displacement array (z,y,x,3), got {field.shape}")
        return {"field": field, "spacing": spacing, "direction": direction, "origin": origin}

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
        self.phases = [] if empty else shared_phases(
            {r: self.phases_by_result[r] for r in results})
        if not self.phases:
            self.clear_surfaces()
            self.phase_slider.setEnabled(False)
            if empty:
                text = (f"Result {', '.join(empty)} has no segmented phases. Run step 2 (Segment) "
                        "and save to that result, or check the folders on the Setup tab.")
            else:
                text = "Result A and Result B have no phase in common."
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
            self.render_timer.start()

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
                raise ValueError("Colouring by the distance between results needs both results: "
                                 "choose 'A and B side by side' or 'A and B overlaid'.")

            surfaces = {result: self._build_surface(result, phase, geometry_source, colouring)
                        for result in results}

            # Surface distance between the two results (vertex to nearest vertex of the other).
            distance_text = ""
            if len(results) == 2:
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

            if len(results) == 2 and mode == MODE_SIDE_BY_SIDE:
                # One fixed offset for every phase, taken from the image grid (which does not
                # change with the cardiac phase), so B only moves when its segmentation does.
                grid_x = self._phase("A", surfaces["A"]["geometry_phase"])["x"]
                shift = 0.4 * float(np.max(grid_x) - np.min(grid_x)) + 5.0
                surfaces["B"]["mesh"].points = (np.asarray(surfaces["B"]["mesh"].points).copy()
                                                + np.array([shift, 0.0, 0.0]))

            for index, result in enumerate(results):
                self.surface_actors[result] = self._add_surface(
                    result, surfaces[result], results, mode, selected_surface, colouring,
                    show_bar=(index == 0))

            if self.first_render:
                self.plotter.reset_camera()
                self.first_render = False
            self.plotter.render()

            references = ", ".join(f"{r} {surfaces[r]['reference']:02d}" for r in results)
            self.phase_label.setText(f"Phase {phase:02d}  |  ED reference: {references}")
            anatomical = colouring in {"Radial strain", "Circumferential strain",
                                       "Longitudinal strain"}
            strain_mode = colouring in STRAIN_KEYS
            lines = [f"Selected phase: {phase:02d}",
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
                lines.append(f"Result {result}: {surface['mesh'].n_points:,} points, "
                             f"{surface['mesh'].n_cells:,} triangles, geometry phase "
                             f"{surface['geometry_phase']:02d}, voxel spacing (mm) "
                             f"{tuple(round(v, 3) for v in surface['spacing'])}")
            if len(results) == 2:
                lines.append({MODE_SIDE_BY_SIDE: "Result B is shifted sideways for display "
                                                 "(axes labels belong to Result A).",
                              MODE_OVERLAID: "Result A: translucent blue surface, "
                                             "Result B: orange wire frame."}.get(mode, ""))
            if geometry_source == "Displacement-deformed ED":
                lines.append(f"Deformation scale: {self.deformation_scale_spin.value():.2f}x")
            self.info_label.setText("\n".join(line for line in lines if line) + distance_text)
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
            output_file = mesh_dir / (f"Phase_{self.current_phase:02d}_Result_{result}_"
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
