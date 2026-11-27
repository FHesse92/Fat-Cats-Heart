"""
Fat Cat's Heart - STEP 2: FCN segmentation
==========================================
Runs the outer- and inner-contour FCN models on every short-axis cine image
(labels: 0 background, 1 myocardium, 2 LV cavity) and writes one 3D grid per cardiac phase:

    <LV 3D grid folder>/Phase_XX/lv_3d_grid.npz

Self-contained: the FCN model (formerly FCN_Model.py) and the crop/reshape helpers
(formerly Helpers.py) are included below. Only TensorFlow/Keras must be installed, and it is
imported when you press Run, not when the app starts.

Backend: segment_short_axis(ctl, ...)
GUI:     SegmentTab (loaded by FatCats_Main)
"""

import csv
import numpy as np
import os
import pydicom
import sys

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QSpinBox,
)

# shared code: FatCats_Main registers itself under this name when run as a script
from FatCats_Main import (
    DISPLACEMENT_FILENAME,
    NPZ_FILENAME,
    TaskTab,
    get_float,
    get_int,
    get_slice_coordinate,
    get_vector,
    list_phases,
)


# ============================================================
# SHORT-AXIS DISCOVERY
# ============================================================


def is_short_axis(ds):
    description = str(getattr(ds, "SeriesDescription", "")).lower()
    protocol = str(getattr(ds, "ProtocolName", "")).lower()
    return (
        "cine_segmented_sax" in description
        or "short axis" in description or "short_axis" in description
        or "short axis" in protocol or "short_axis" in protocol
    )


def read_sax_metadata(path, require_sax, counters):
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    if not hasattr(ds, "SOPClassUID"):
        return None
    if require_sax and not is_short_axis(ds):
        return None

    trigger = get_float(ds, "TriggerTime")
    if trigger is None:
        counters["no_trigger"] += 1
        return None

    position = get_vector(ds, "ImagePositionPatient", 3)
    orientation = get_vector(ds, "ImageOrientationPatient", 6)
    pixel_spacing = get_vector(ds, "PixelSpacing", 2)
    if position is None or orientation is None or pixel_spacing is None \
            or np.any(pixel_spacing <= 0):
        counters["bad_geometry"] += 1
        return None

    return {
        "path": path,
        "series_uid": str(getattr(ds, "SeriesInstanceUID", "unknown")),
        "study_uid": str(getattr(ds, "StudyInstanceUID", "unknown")),
        "frame_uid": str(getattr(ds, "FrameOfReferenceUID", "unknown")),
        "description": str(getattr(ds, "SeriesDescription", "")),
        "trigger": trigger,
        "position": position,
        "orientation": orientation,
        "pixel_spacing": pixel_spacing,
        "slice_coordinate": get_slice_coordinate(ds),
        "instance": get_int(ds, "InstanceNumber", 0),
        "rows": int(ds.Rows),
        "columns": int(ds.Columns),
    }


def load_short_axis_series(ctl, source_dir, require_sax):
    files = [p for p in Path(source_dir).rglob("*") if p.is_file()]
    ctl.log(f"Scanning {len(files):,} files for short-axis cine images...")
    series = defaultdict(list)
    counters = defaultdict(int)

    for n, path in enumerate(files):
        if n % 25 == 0:
            ctl.check()
            ctl.progress(n, len(files))
        try:
            record = read_sax_metadata(path, require_sax, counters)
        except Exception:  # noqa: BLE001
            counters["unreadable"] += 1
            continue
        if record is not None:
            series[(record["study_uid"], record["frame_uid"], record["series_uid"])].append(record)

    if counters["no_trigger"]:
        ctl.log(f"Skipped {counters['no_trigger']} images without TriggerTime.")
    if counters["bad_geometry"]:
        ctl.log(f"Skipped {counters['bad_geometry']} images with incomplete geometry.")
    if not series:
        raise RuntimeError(
            "No eligible short-axis DICOM images found. Check the source folder and the "
            "'require SAX in SeriesDescription' option."
        )
    ctl.log(f"Short-axis series found: {len(series)}")

    for records in series.values():
        records.sort(key=lambda r: (r["trigger"], r["instance"], r["path"].name))
        if len({r["trigger"] for r in records}) != len(records):
            ctl.log(f"WARNING: repeated TriggerTime values in {records[0]['description']}")
    return series


def read_dicom_image(path):
    ds = pydicom.dcmread(path)
    image = ds.pixel_array
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D image, got {image.shape}: {path}")
    return image.astype(np.float32)[..., None]


# ============================================================
# PREDICTION TO MASK AND PHYSICAL GRID
# ============================================================


def reshape(ndarray, to_shape):
    '''Reshapes a center cropped (or padded) array back to its original shape.'''
    h_in, w_in, d_in = ndarray.shape
    h_out, w_out, d_out = to_shape

    if h_in > h_out:  # center crop along h dimension
        h_offset = (h_in - h_out) // 2
        ndarray = ndarray[h_offset:(h_offset + h_out), :, :]
    else:  # zero pad along h dimension
        pad_h = h_out - h_in
        rem = pad_h % 2
        pad_dim_h = (pad_h // 2, pad_h // 2 + rem)
        # npad is a tuple of (n_before, n_after) for each (h, w, d) dimension
        npad = (pad_dim_h, (0, 0), (0, 0))
        ndarray = np.pad(ndarray, npad, 'constant', constant_values=0)

    if w_in > w_out:  # center crop along w dimension
        w_offset = (w_in - w_out) // 2
        ndarray = ndarray[:, w_offset:(w_offset + w_out), :]
    else:  # zero pad along w dimension
        pad_w = w_out - w_in
        rem = pad_w % 2
        pad_dim_w = (pad_w // 2, pad_w // 2 + rem)
        npad = ((0, 0), pad_dim_w, (0, 0))
        ndarray = np.pad(ndarray, npad, 'constant', constant_values=0)

    return ndarray  # reshaped


def center_crop(ndarray, crop_size):
    """Pad and center-crop a rank-3 array (height, width, depth).

    Args:
        ndarray: NumPy array with shape (height, width, depth).
        crop_size: Positive integer specifying the square output size.

    Returns:
        Cropped array with shape (crop_size, crop_size, depth).
    """
    if not isinstance(crop_size, (int, np.integer)) or isinstance(crop_size, bool) or crop_size <= 0:
        raise ValueError("crop_size must be a positive integer")

    if ndarray.ndim != 3:
        raise ValueError(
            f"Expected a rank-3 array (height, width, depth), "
            f"got shape {ndarray.shape}"
        )

    h, w, d = ndarray.shape

    # Pad dimensions that are smaller than crop_size
    pad_h = max(0, crop_size - h)
    pad_w = max(0, crop_size - w)

    # Put any extra pixel on the bottom or right
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    if pad_h > 0 or pad_w > 0:
        padding = (
            (pad_top, pad_bottom),
            (pad_left, pad_right),
            (0, 0)
        )
        ndarray = np.pad(
            ndarray,
            padding,
            mode="constant",
            constant_values=0
        )

    # Center crop using integer offsets
    h, w, d = ndarray.shape
    h_offset = (h - crop_size) // 2
    w_offset = (w - crop_size) // 2

    cropped = ndarray[
        h_offset:h_offset + crop_size,
        w_offset:w_offset + crop_size,
        :
    ]

    return cropped


# ============================================================
# FCN MODEL (formerly FCN_Model.py)
# ============================================================


@lru_cache(maxsize=1)
def get_fcn_model_builder():
    """Return fcn_model(input_shape, num_classes, weights=None).

    This is the former FCN_Model.py. TensorFlow is imported here, on first use, so the app
    starts quickly without it and the CUDA device chosen on the Setup tab is applied before
    TensorFlow loads."""
    import tensorflow as tf
    from tensorflow.keras import optimizers
    from tensorflow.keras.layers import (
        Average,
        Conv2D,
        Conv2DTranspose,
        Dropout,
        Input,
        Lambda,
        Layer,
        MaxPooling2D,
        ZeroPadding2D,
    )
    from tensorflow.keras.models import Model

    def mvn(tensor):
        """Per-sample, per-channel spatial mean-variance normalization."""
        epsilon = 1e-6

        mean = tf.reduce_mean(
            tensor, axis=(1, 2), keepdims=True
        )

        variance = tf.reduce_mean(
            tf.square(tensor - mean),
            axis=(1, 2),
            keepdims=True
        )

        std = tf.sqrt(variance)

        return (tensor - mean) / (std + epsilon)

    class CropToReference(Layer):
        """
        Centrally crop the second tensor to match the spatial
        dimensions (height and width) of the first tensor.
        """

        def call(self, inputs):
            reference, tensor = inputs

            ref_shape = tf.shape(reference)
            tensor_shape = tf.shape(tensor)

            crop_top = (tensor_shape[1] - ref_shape[1]) // 2
            crop_left = (tensor_shape[2] - ref_shape[2]) // 2

            begin = tf.stack([0, crop_top, crop_left, 0])
            size = tf.stack([
                tensor_shape[0],
                ref_shape[1],
                ref_shape[2],
                tensor_shape[3]
            ])

            return tf.slice(tensor, begin, size)

        def compute_output_shape(self, input_shape):
            reference_shape, tensor_shape = input_shape

            return (
                tensor_shape[0],
                reference_shape[1],
                reference_shape[2],
                tensor_shape[3]
            )

    def dice_coef(y_true, y_pred, smooth=0.0):
        """Average Dice coefficient across the batch."""
        axes = (1, 2, 3)

        intersection = tf.reduce_sum(
            y_true * y_pred, axis=axes
        )

        summation = (
            tf.reduce_sum(y_true, axis=axes)
            + tf.reduce_sum(y_pred, axis=axes)
        )

        dice = (
            2.0 * intersection + smooth
        ) / (summation + smooth)

        return tf.reduce_mean(dice)


    def dice_coef_loss(y_true, y_pred):
        return 1.0 - dice_coef(
            y_true, y_pred, smooth=10.0
        )


    def jaccard_coef(y_true, y_pred, smooth=0.0):
        """Average Jaccard coefficient across the batch."""
        axes = (1, 2, 3)

        intersection = tf.reduce_sum(
            y_true * y_pred, axis=axes
        )

        union = (
            tf.reduce_sum(y_true, axis=axes)
            + tf.reduce_sum(y_pred, axis=axes)
            - intersection
        )

        jaccard = (
            intersection + smooth
        ) / (union + smooth)

        return tf.reduce_mean(jaccard)

    def fcn_model(input_shape, num_classes, weights=None):
        ''' "Skip" FCN architecture similar to Long et al., 2015
        https://arxiv.org/abs/1411.4038
        '''
        if num_classes == 2:
            num_classes = 1
            loss = dice_coef_loss
            activation = 'sigmoid'
        else:
            loss = 'categorical_crossentropy'
            activation = 'softmax'

        kwargs = dict(
            kernel_size=3,
            strides=1,
            activation='relu',
            padding='same',
            use_bias=True,
            kernel_initializer='glorot_uniform',
            bias_initializer='zeros',
            bias_regularizer=None,
            activity_regularizer=None,
            kernel_constraint=None,
            bias_constraint=None,
            trainable=True,
        )
    


    
        data = Input(shape=input_shape, dtype='float32', name='data')
        #mvn0 = Lambda(mvn,output_shape=(200, 200, 1), name='mvn0')(data)
        mvn0 = Lambda(mvn, name='mvn0')(data)
        pad = ZeroPadding2D(padding=5, name='pad')(mvn0)

        conv1 = Conv2D(filters=64, name='conv1', **kwargs)(pad)
        #mvn1 = Lambda(mvn, output_shape=(210, 210, 64), name='mvn1')(conv1)
        mvn1 = Lambda(mvn, name='mvn1')(conv1)
    
        conv2 = Conv2D(filters=64, name='conv2', **kwargs)(mvn1)
        #mvn2 = Lambda(mvn,output_shape=(210, 210, 64), name='mvn2')(conv2)
        mvn2 = Lambda(mvn, name='mvn2')(conv2)

        conv3 = Conv2D(filters=64, name='conv3', **kwargs)(mvn2)
        #mvn3 = Lambda(mvn, output_shape=(210, 210, 64), name='mvn3')(conv3)
        mvn3 = Lambda(mvn, name='mvn3')(conv3)
        pool1 = MaxPooling2D(pool_size=3, strides=2,
                        padding='valid', name='pool1')(mvn3)

    
        conv4 = Conv2D(filters=128, name='conv4', **kwargs)(pool1)
        #mvn4 = Lambda(mvn, output_shape=( 104, 104, 128), name='mvn4')(conv4)
        mvn4 = Lambda(mvn, name='mvn4')(conv4)

        conv5 = Conv2D(filters=128, name='conv5', **kwargs)(mvn4)
        #mvn5 = Lambda(mvn,output_shape=( 104, 104, 128), name='mvn5')(conv5)
        mvn5 = Lambda(mvn, name='mvn5')(conv5)

        conv6 = Conv2D(filters=128, name='conv6', **kwargs)(mvn5)
        #mvn6 = Lambda(mvn,output_shape=( 104, 104, 128), name='mvn6')(conv6)
        mvn6 = Lambda(mvn, name='mvn6')(conv6)

        conv7 = Conv2D(filters=128, name='conv7', **kwargs)(mvn6)
        #mvn7 = Lambda(mvn, output_shape=( 104, 104, 128), name='mvn7')(conv7)
        mvn7 = Lambda(mvn, name='mvn7')(conv7)
        pool2 = MaxPooling2D(pool_size=3, strides=2,
                        padding='valid', name='pool2')(mvn7)


        conv8 = Conv2D(filters=256, name='conv8', **kwargs)(pool2)
        #mvn8 = Lambda(mvn, output_shape = ( 51, 51, 256), name='mvn8')(conv8)
        mvn8 = Lambda(mvn, name='mvn8')(conv8)

        conv9 = Conv2D(filters=256, name='conv9', **kwargs)(mvn8)
        #mvn9 = Lambda(mvn,output_shape = ( 51, 51, 256), name='mvn9')(conv9)
        mvn9 = Lambda(mvn, name='mvn9')(conv9)

        conv10 = Conv2D(filters=256, name='conv10', **kwargs)(mvn9)
        #mvn10 = Lambda(mvn,output_shape = ( 51, 51, 256), name='mvn10')(conv10)
        mvn10 = Lambda(mvn, name='mvn10')(conv10)

        conv11 = Conv2D(filters=256, name='conv11', **kwargs)(mvn10)
        #mvn11 = Lambda(mvn,output_shape = ( 51, 51, 256), name='mvn11')(conv11)
        mvn11 = Lambda(mvn, name='mvn11')(conv11)
        pool3 = MaxPooling2D(pool_size=3, strides=2,
                        padding='valid', name='pool3')(mvn11)
        drop1 = Dropout(rate=0.5, name='drop1')(pool3)


        conv12 = Conv2D(filters=512, name='conv12', **kwargs)(drop1)
        #mvn12 = Lambda(mvn, output_shape=(25, 25, 512), name='mvn12')(conv12)
        mvn12 = Lambda(mvn, name='mvn12')(conv12)

        conv13 = Conv2D(filters=512, name='conv13', **kwargs)(mvn12)
        #mvn13 = Lambda(mvn,output_shape=(25, 25, 512),name='mvn13')(conv13)
        mvn13 = Lambda(mvn, name='mvn13')(conv13)

        conv14 = Conv2D(filters=512, name='conv14', **kwargs)(mvn13)
        #mvn14 = Lambda(mvn,output_shape=(25, 25, 512), name='mvn14')(conv14)
        mvn14 = Lambda(mvn, name='mvn14')(conv14)

        conv15 = Conv2D(filters=512, name='conv15', **kwargs)(mvn14)
        #mvn15 = Lambda(mvn, output_shape=(25, 25, 512), name='mvn15')(conv15)
        mvn15 = Lambda(mvn, name='mvn15')(conv15)
        drop2 = Dropout(rate=0.5, name='drop2')(mvn15)


        score_conv15 = Conv2D(filters=num_classes, kernel_size=1,
                            strides=1, activation=None, padding='valid',
                            kernel_initializer='glorot_uniform', use_bias=True,
                            name='score_conv15')(drop2)
        upsample1 = Conv2DTranspose(filters=num_classes, kernel_size=3,
                            strides=2, activation=None, padding='valid',
                            kernel_initializer='glorot_uniform', use_bias=False,
                            name='upsample1')(score_conv15)
        score_conv11 = Conv2D(filters=num_classes, kernel_size=1,
                            strides=1, activation=None, padding='valid',
                            kernel_initializer='glorot_uniform', use_bias=True,
                            name='score_conv11')(mvn11)
        crop1 = CropToReference(name='crop1')([upsample1, score_conv11])
        #crop1 = Lambda(crop,output_shape= (51, 51, 1), name='crop1')([upsample1, score_conv11])
        #crop1 = Lambda(crop, name='crop1')([upsample1, score_conv11])
        fuse_scores1 = Average(name='fuse_scores1')([crop1, upsample1])
        #fuse_scores1 = average([crop1, upsample1], name='fuse_scores1')
    
        upsample2 = Conv2DTranspose(filters=num_classes, kernel_size=3,
                            strides=2, activation=None, padding='valid',
                            kernel_initializer='glorot_uniform', use_bias=False,
                            name='upsample2')(fuse_scores1)
        score_conv7 = Conv2D(filters=num_classes, kernel_size=1,
                            strides=1, activation=None, padding='valid',
                            kernel_initializer='glorot_uniform', use_bias=True,
                            name='score_conv7')(mvn7)
        crop2 = CropToReference(name='crop2')([upsample2, score_conv7])
        #crop2 = Lambda(crop,output_shape=(103, 103, 1), name='crop2')([upsample2, score_conv7])
        #crop2 = Lambda(crop, name='crop2')([upsample2, score_conv7])
        fuse_scores2 = Average(name='fuse_scores2')([crop2, upsample2])
        #fuse_scores2 = average([crop2, upsample2], name='fuse_scores2')
    
        upsample3 = Conv2DTranspose(filters=num_classes, kernel_size=3,
                            strides=2, activation=None, padding='valid',
                            kernel_initializer='glorot_uniform', use_bias=False,
                            name='upsample3')(fuse_scores2)
        crop3 = CropToReference(name='crop3')([data, upsample3])
        #crop3 = Lambda(crop, output_shape=(200, 200, 1), name='crop3')([data, upsample3])
        #crop3 = Lambda(crop, name='crop3')([data, upsample3])
        predictions = Conv2D(filters=num_classes, kernel_size=1,
                            strides=1, activation=activation, padding='valid',
                            kernel_initializer='glorot_uniform', use_bias=True,
                            name='predictions')(crop3)
    
        model = Model(inputs=data, outputs=predictions)
        if weights is not None:
            model.load_weights(weights)
        sgd = optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
        model.compile(optimizer=sgd, loss=loss,
                      metrics=['accuracy', dice_coef, jaccard_coef])

        return model

    return fcn_model


def prediction_to_mask(prediction, original_shape, reshape):
    """Map one model output back to the original image size as a binary mask."""
    reshaped = np.asarray(reshape(np.asarray(prediction), to_shape=(*original_shape, 1)))

    if reshaped.ndim == 3 and reshaped.shape[-1] > 1:
        mask = np.argmax(reshaped, axis=-1) == 1
    else:
        mask = np.squeeze(reshaped) > 0.5

    if mask.shape != tuple(original_shape):
        import cv2
        mask = cv2.resize(mask.astype(np.uint8), (original_shape[1], original_shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask.astype(np.uint8)


def make_physical_grid(records, volume_shape):
    """X, Y, Z patient coordinates (mm) for every voxel; each slice uses its own geometry."""
    nz, ny, nx = volume_shape
    row_indices, col_indices = np.meshgrid(
        np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij"
    )
    grid_x = np.empty(volume_shape, dtype=np.float32)
    grid_y = np.empty(volume_shape, dtype=np.float32)
    grid_z = np.empty(volume_shape, dtype=np.float32)

    for k, record in enumerate(records):
        origin = record["position"]
        orientation = record["orientation"]
        row_spacing, col_spacing = record["pixel_spacing"]
        direction_columns = orientation[:3]
        direction_rows = orientation[3:]
        xyz = (
            origin[:, None, None]
            + direction_columns[:, None, None] * (col_indices * col_spacing)[None, :, :]
            + direction_rows[:, None, None] * (row_indices * row_spacing)[None, :, :]
        )
        grid_x[k], grid_y[k], grid_z[k] = xyz[0], xyz[1], xyz[2]
    return grid_x, grid_y, grid_z


# ============================================================
# SEGMENT AND SAVE ONE 3D GRID PER PHASE
# ============================================================


def save_phase_grid(ctl, grid_dir, phase_index, records, export_csv):
    records.sort(key=lambda r: (r["slice_coordinate"] is None,
                                r["slice_coordinate"] if r["slice_coordinate"] is not None else 0.0,
                                r["path"].name))

    shapes = {r["labels"].shape for r in records}
    if len(shapes) != 1:
        raise ValueError(f"Phase {phase_index}: inconsistent image dimensions: {shapes}")

    orientations = np.array([r["orientation"] for r in records])
    if not np.allclose(orientations, orientations[0], atol=1e-4):
        raise ValueError(f"Phase {phase_index}: slice orientations differ. "
                         "Resample slices to a common 3D grid before meshing.")

    labels = np.stack([r["labels"] for r in records], axis=0)
    outer_volume = np.stack([r["outer_mask"] for r in records], axis=0)
    inner_volume = np.stack([r["inner_mask"] for r in records], axis=0)
    grid_x, grid_y, grid_z = make_physical_grid(records, labels.shape)

    phase_dir = Path(grid_dir) / f"Phase_{phase_index:02d}"
    phase_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        phase_dir / NPZ_FILENAME,
        labels=labels.astype(np.uint8),
        outer_mask=outer_volume.astype(np.uint8),
        inner_mask=inner_volume.astype(np.uint8),
        grid_x_mm=grid_x, grid_y_mm=grid_y, grid_z_mm=grid_z,
        slice_positions_mm=np.asarray([r["slice_coordinate"] for r in records], dtype=np.float32),
        trigger_times_ms=np.asarray([r["trigger"] for r in records], dtype=np.float32),
        image_positions=np.stack([r["position"] for r in records]),
        image_orientations=np.stack([r["orientation"] for r in records]),
        pixel_spacings=np.stack([r["pixel_spacing"] for r in records]),
        source_files=np.asarray([str(r["path"]) for r in records]),
    )

    if export_csv:
        k, j, i = np.nonzero(labels)
        with (phase_dir / "lv_voxel_coordinates.csv").open("w", newline="",
                                                           encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["x_mm", "y_mm", "z_mm", "label", "slice_index",
                             "row_index", "column_index"])
            writer.writerows(zip(grid_x[k, j, i], grid_y[k, j, i], grid_z[k, j, i],
                                 labels[k, j, i], k, j, i))

    ctl.log(f"Phase {phase_index:02d}: shape={labels.shape}, slices={len(records)}, "
            f"myocardium voxels={int(np.sum(labels == 1))}, cavity voxels={int(np.sum(labels == 2))}")


def segment_short_axis(ctl, source_dir, grid_dir, outer_weights, inner_weights,
                       gpu, crop_size, batch_size, require_sax, export_csv):
    """FCN segmentation of every SAX image, then one 3D labelled grid per cardiac phase."""
    source_dir, grid_dir = Path(source_dir), Path(grid_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {source_dir}")
    for weights in (outer_weights, inner_weights):
        if not Path(weights).is_file():
            raise FileNotFoundError(f"Model weights not found: {weights}")

    # --- choose the GPU, then import TensorFlow (fail early, before the slow scan) ---
    if gpu.strip():
        if "tensorflow" in sys.modules:
            ctl.log("NOTE: TensorFlow is already loaded in this session; the GPU setting "
                    "only takes effect after restarting the app.")
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu.strip()
    try:
        fcn_model = get_fcn_model_builder()
    except ImportError as exc:
        raise ImportError(
            f"TensorFlow/Keras could not be imported ({exc}). "
            "Install it (pip install tensorflow) to run segmentation."
        ) from exc

    series = load_short_axis_series(ctl, source_dir, require_sax)
    all_records = [r for records in series.values() for r in records]

    input_shape = (crop_size, crop_size, 1)
    ctl.log("Loading FCN models...")
    outer_model = fcn_model(input_shape, 2, weights=str(outer_weights))
    inner_model = fcn_model(input_shape, 2, weights=str(inner_weights))

    images = np.zeros((len(all_records), crop_size, crop_size, 1), dtype=np.float32)
    original_shapes = []
    ctl.log(f"Preparing {len(all_records)} SAX images...")
    for index, record in enumerate(all_records):
        if index % 20 == 0:
            ctl.check()
        image = read_dicom_image(record["path"])
        original_shapes.append(image.shape[:2])
        cropped = center_crop(image, crop_size=crop_size)
        if cropped.shape != input_shape:
            raise ValueError(f"Unexpected crop shape {cropped.shape} for {record['path']}")
        images[index] = cropped

    total_steps = 2 * len(images)
    chunk = max(int(batch_size), 1) * 4

    def predict(model, offset, name):
        ctl.log(f"Predicting {name} masks...")
        outputs = []
        for start in range(0, len(images), chunk):
            ctl.check()
            outputs.append(np.asarray(model.predict(images[start:start + chunk],
                                                    batch_size=int(batch_size), verbose=0)))
            ctl.progress(offset + min(start + chunk, len(images)), total_steps)
        return np.concatenate(outputs, axis=0)

    outer_predictions = predict(outer_model, 0, "outer")
    inner_predictions = predict(inner_model, len(images), "inner")

    for index, record in enumerate(all_records):
        shape = original_shapes[index]
        outer = prediction_to_mask(outer_predictions[index], shape, reshape)
        inner = prediction_to_mask(inner_predictions[index], shape, reshape)
        inner = inner * outer  # cavity cannot lie outside the outer contour
        myocardium = np.clip(outer.astype(np.int16) - inner.astype(np.int16), 0, 1).astype(np.uint8)
        record["outer_mask"] = outer
        record["inner_mask"] = inner
        record["labels"] = myocardium + 2 * inner  # 0 bg, 1 myocardium, 2 cavity

    # --- one 3D grid per phase: align by TriggerTime rank within each series ---
    phase_groups = defaultdict(list)
    by_series = defaultdict(list)
    for record in all_records:
        by_series[record["series_uid"]].append(record)
    for images_in_series in by_series.values():
        images_in_series.sort(key=lambda r: (r["trigger"], r["instance"], r["path"].name))
        for phase_index, record in enumerate(images_in_series):
            phase_groups[phase_index].append(record)

    grid_dir.mkdir(parents=True, exist_ok=True)
    failed_phases = []
    for phase_index, phase_records in sorted(phase_groups.items()):
        ctl.check()
        if len(phase_records) != len(by_series):
            ctl.log(f"WARNING Phase {phase_index:02d}: {len(phase_records)} images "
                    f"for {len(by_series)} series.")
        try:
            save_phase_grid(ctl, grid_dir, phase_index, phase_records, export_csv)
        except Exception as exc:  # noqa: BLE001
            failed_phases.append(phase_index)
            ctl.log(f"ERROR Phase {phase_index:02d} not saved: {exc}")

    stale = [p for p in list_phases(grid_dir)
             if (grid_dir / f"Phase_{p:02d}" / DISPLACEMENT_FILENAME).is_file()]
    if stale:
        ctl.log("\nNOTE: displacement files from an earlier run exist. They were computed on the "
                "previous segmentation - re-run step 4 (Displacement).")
    ctl.log("\nSegmentation finished." + (f" Failed phases: {failed_phases}" if failed_phases else ""))
    ctl.log(f"3D phase grids saved under: {grid_dir}")
    return {"phases": len(phase_groups) - len(failed_phases)}


# ============================================================
# TAB
# ============================================================


class SegmentTab(TaskTab):
    def __init__(self, ctx):
        super().__init__(
            ctx, "2  Segment with the FCN",
            "Runs the outer- and inner-contour FCN models on every short-axis cine image, labels "
            "0 = background, 1 = myocardium, 2 = LV cavity, and writes one 3D grid per cardiac "
            "phase to <LV 3D grid folder>/Phase_XX/lv_3d_grid.npz. Needs TensorFlow/Keras and the "
            "two weights files from the Setup tab.")
        self.source_combo = QComboBox()
        self.source_combo.addItems(["Raw DICOM folder", "Re-organised SAX folder"])
        self.form.addRow("Read images from", self.source_combo)
        self.require_sax = QCheckBox("Only series whose description says short-axis (cine_segmented_sax)")
        self.require_sax.setChecked(True)
        self.form.addRow(self.require_sax)
        self.csv_check = QCheckBox("Also export voxel coordinates to CSV (large files)")
        self.csv_check.setChecked(True)
        self.form.addRow(self.csv_check)
        self.crop_spin = QSpinBox()
        self.crop_spin.setRange(64, 512)
        self.crop_spin.setValue(200)
        self.form.addRow("Centre-crop size (px)", self.crop_spin)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 256)
        self.batch_spin.setValue(32)
        self.form.addRow("Batch size", self.batch_spin)

    def make_job(self):
        ctx = self.ctx
        source = Path(ctx.raw_dir) if self.source_combo.currentIndex() == 0 \
            else Path(ctx.reorg_dir) / "SAX"
        if not source.is_dir():
            raise ValueError(f"Image folder not found:\n{source}")
        for label, p in (("Outer weights", ctx.outer_weights), ("Inner weights", ctx.inner_weights)):
            if not Path(p).is_file():
                raise ValueError(f"{label} file not found:\n{p}\n\nSet it on the Setup tab.")
        args = (source, ctx.grid_dir, ctx.outer_weights, ctx.inner_weights,
                ctx.gpu, self.crop_spin.value(), self.batch_spin.value(),
                self.require_sax.isChecked(), self.csv_check.isChecked())
        return lambda ctl: segment_short_axis(ctl, *args)

    def after_success(self, result):
        self.ctx.grid_changed.emit()
