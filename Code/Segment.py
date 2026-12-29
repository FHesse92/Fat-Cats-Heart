"""
Fat Cat's Heart - FCN segmentation
==========================================
Segments every short-axis cine image with the model chosen on the tab and writes one 3D grid
per cardiac phase (labels: 0 background, 1 myocardium, 2 LV cavity):

    <LV 3D grid folder>/Phase_XX/lv_3d_grid.npz

Models (choose on the tab; each framework is imported only when you press Run):
  - FCN (built-in): the original outer/inner-contour FCN, code of FCN_Model.py and Helpers.py
    included below. Needs TensorFlow/Keras and the two .h5 weights files.
  - CineMA (cine MRI foundation model, mathpluscode/CineMA, MIT licence): a 3D network fine-tuned
    for short-axis segmentation. Needs PyTorch and the 'cinema' package; the weights are downloaded
    from Hugging Face on first use. Its LV myocardium and LV cavity labels are converted to the
    same outer/inner masks as the FCN; the RV label is ignored.
  - PULSE (github.com/BRAIN-Lab-AI/PULSE, MIT licence): a 2.5D DINOv2 + DPT network trained on
    ACDC, run as a 5-fold ensemble with flip averaging. Needs PyTorch, 'transformers' and the
    downloaded fold weights (folder set on the Setup tab). Same label handling as CineMA.
  - Rule-Based Segmentation: no network. The left-ventricular blood pool is found with rays to the
    dark myocardium (see 'EF FROM THE BLOOD-POOL AREA' below). LV cavity only: there is no wall, so
    mass, wall thickness and strain are not available. Needs bright-blood (bSSFP) cines.

Backend: segment_short_axis(ctl, ...)
GUI:     SegmentTab (loaded by Main)
"""

import csv
import json
import math
import numpy as np
import os

# switch the oneDNN notice off before TensorFlow is loaded
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # 0 = all, 1 = hide INFO, 2 = also hide WARNING, 3 = also hide ERROR
import pydicom
import re
import sys

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates
from scipy.ndimage import label as label_regions
from scipy.spatial import ConvexHull

from PyQt5.QtGui import QColor, QFont, QImage, QPainter
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSpinBox,
    QWidget,
)

# shared code: Main registers itself under this name when run as a script
from Reorganise import RICH_ROLE, RichComboBox, name_html  # drop-down showing bold dark-red names
from Main import (
    APP_NAME,
    Cancelled,
    DISPLACEMENT_FILENAME,
    NPZ_FILENAME,
    check_h5_file,
    check_pulse_weights,
    pulse_fold_number,
    pulse_weights_info,
    RV_NPZ_FILENAME,
    RESULT_KEYS,
    TaskTab,
    get_float,
    get_int,
    get_slice_coordinate,
    get_vector,
    list_lv_phases,
    list_phases,
    list_rv_phases,
    slot_name,
    slot_reorg,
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

    dropped_same, dropped_different, example = 0, 0, None
    for key, records in list(series.items()):
        records.sort(key=lambda r: (r["trigger"], r["instance"], r["path"].name))
        if len({r["trigger"] for r in records}) == len(records):
            continue
        # one image per TriggerTime: a repeated time is a duplicate (the same image stored twice,
        # e.g. a folder copied or re-organised twice) and would double the number of phases
        kept, last = [], None
        for record in records:
            if last is not None and record["trigger"] == last["trigger"]:
                if _same_pixels(record["path"], last["path"]):
                    dropped_same += 1
                else:
                    dropped_different += 1
                if example is None:
                    example = (last["path"], record["path"])
                continue
            kept.append(record)
            last = record
        series[key] = kept
    if dropped_same or dropped_different:
        ctl.log(f"Repeated TriggerTime values: {dropped_same + dropped_different} images ignored, so that "
                "each slice has one image per phase "
                f"({dropped_same} had pixel data identical to the image kept"
                + (f", {dropped_different} DIFFER from it - check the source folder" if dropped_different else "")
                + f"). Example: kept {example[0]}, ignored {example[1]}")
    return series


def _same_pixels(path_a, path_b):
    """True when two DICOM files hold identical pixel data."""
    try:
        return pydicom.dcmread(path_a).PixelData == pydicom.dcmread(path_b).PixelData
    except Exception:  # noqa: BLE001
        return False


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
    import logging
    import tensorflow as tf
    # TF_CPP_MIN_LOG_LEVEL only silences TensorFlow's C++ messages; Python-side warnings such as
    # "tf.placeholder is deprecated" come from this logger (and from absl), so raise both.
    if hasattr(tf, "get_logger"):
        tf.get_logger().setLevel(logging.ERROR)
    try:
        from absl import logging as absl_logging
        absl_logging.set_verbosity(absl_logging.ERROR)
    except ImportError:
        pass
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
# PULSE PREDICTION (2.5D DINOv2 model; PyTorch + 'transformers', imported on first use)
# ============================================================
# Follows pulse/infer.py and pulse_seg.py of github.com/BRAIN-Lab-AI/PULSE (MIT licence); the
# network below is a copy of their PULSESeg so that no clone of the repository is needed:
#   - one 2D slice at a time, with the slices above and below as extra channels (2.5D); the first
#     and last slice reuse themselves as the missing neighbour
#   - every slice is z-scored on its own, resized to 256 x 256 (bilinear)
#   - softmax averaged over the fold models and 4 flips (none, left-right, up-down, both)
#   - output classes: 0 background, 1 right ventricle, 2 myocardium, 3 left ventricle cavity
# Not included: the repository's 'postprocess' step (its file is not part of what was provided);
# the LV cleanup of this app (largest connected LV region, non-LV masks shown in the 2D Viewer) is used.

PULSE_IMG_SIZE = 256
PULSE_NUM_CLASSES = 4
PULSE_SLICE_BATCH = 8          # slices per forward pass
PULSE_BACKBONE = "facebook/dinov2-base"


def pulse_zscore(array):
    array = np.asarray(array, dtype=np.float32)
    return (array - array.mean()) / (array.std() + 1e-8)


def pulse_volume_labels(volume, run_probs, img_size=PULSE_IMG_SIZE, batch=PULSE_SLICE_BATCH):
    """Label map (H, W, S) for one phase volume (H, W, S), like predict() in PULSE's infer.py.

    run_probs(array (n, 3, img, img) float32) -> softmax probabilities (n, 4, img, img)."""
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("OpenCV is required for PULSE (pip install opencv-python).") from exc

    volume = np.asarray(volume, dtype=np.float32)
    height, width, slices = volume.shape
    resized = [cv2.resize(np.ascontiguousarray(pulse_zscore(volume[..., k])), (img_size, img_size),
                          interpolation=cv2.INTER_LINEAR) for k in range(slices)]
    out = np.zeros((height, width, slices), dtype=np.uint8)
    for start in range(0, slices, batch):
        indices = list(range(start, min(start + batch, slices)))
        x = np.stack([np.stack([resized[max(k - 1, 0)], resized[k], resized[min(k + 1, slices - 1)]],
                               axis=0) for k in indices]).astype(np.float32)
        probs = np.asarray(run_probs(x))
        if probs.shape != (len(indices), PULSE_NUM_CLASSES, img_size, img_size):
            raise ValueError(f"PULSE returned probabilities of shape {probs.shape}")
        prediction = probs.argmax(axis=1).astype(np.uint8)
        for i, k in enumerate(indices):
            out[..., k] = cv2.resize(prediction[i], (width, height), interpolation=cv2.INTER_NEAREST)
    return out


class PulsePredictor:
    """The only place that runs PULSE models: softmax probabilities averaged over folds and flips."""

    FLIPS = ((False, False), (True, False), (False, True), (True, True))

    def __init__(self, torch_module, models, device, flip_average=True):
        self.torch = torch_module
        self.models = models
        self.device = device
        self.flip_average = flip_average

    def __call__(self, batch):
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(self.device)
        flips = self.FLIPS if self.flip_average else self.FLIPS[:1]
        total, count = None, 0
        with torch.no_grad():
            for model in self.models:
                for flip_h, flip_v in flips:
                    xi = x
                    if flip_h:
                        xi = xi.flip(-1)
                    if flip_v:
                        xi = xi.flip(-2)
                    out = model(xi)
                    main = out[0] if isinstance(out, tuple) else out
                    probs = torch.softmax(main, 1)
                    if flip_h:
                        probs = probs.flip(-1)
                    if flip_v:
                        probs = probs.flip(-2)
                    total = probs if total is None else total + probs
                    count += 1
        return (total / count).float().cpu().numpy()


def find_pulse_checkpoints(path, fold=None):
    """Checkpoint files in a PULSE weights folder (or the single file given); fold=None = all."""
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"PULSE weights not found: {path}")
    found = (sorted(path.glob("fold_*/best_model.pth")) or sorted(path.glob("fold_*.pth"))
             or sorted(path.glob("*/best_model.pth")) or sorted(path.glob("*.pth")))
    if not found:
        raise FileNotFoundError(
            f"No PULSE checkpoints in {path}. Expected fold_0/best_model.pth ... fold_4/best_model.pth "
            "(or fold_0.pth ... fold_4.pth) - see checkpoints/README.md of the PULSE repository.")
    if fold is None:
        return found
    chosen = [p for p in found if pulse_fold_number(p.relative_to(path).as_posix()) == int(fold)]
    if not chosen:
        seen = sorted({n for n in (pulse_fold_number(p.relative_to(path).as_posix()) for p in found)
                       if n is not None})
        raise FileNotFoundError(
            f"No checkpoint for fold {fold} in {path}. Checkpoints found: "
            + ", ".join(p.relative_to(path).as_posix() for p in found[:8])
            + (f" (fold numbers read from the names: {seen})" if seen else
               " (no fold number could be read from these names)"))
    return chosen


@lru_cache(maxsize=1)
def get_pulse_model_class():
    """PULSESeg network (copied from pulse_seg.py of the PULSE repository, MIT licence)."""
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import Dinov2Config, Dinov2Model

    def make_config(from_hub=False):
        if from_hub:  # only the small config file is downloaded, not the DINOv2 weights
            return Dinov2Config.from_pretrained(PULSE_BACKBONE)
        return Dinov2Config(hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                            mlp_ratio=4, hidden_act="gelu", layer_norm_eps=1e-6, image_size=518,
                            patch_size=14, num_channels=3, qkv_bias=True, layerscale_value=1.0,
                            drop_path_rate=0.0, use_swiglu_ffn=False)

    class ResBlock(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.GELU(),
                nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch))

        def forward(self, x):
            return F.gelu(x + self.net(x))

    class DPTDecoderDS(nn.Module):
        def __init__(self, embed_dim=768, ch=256, num_classes=4, out_size=256):
            super().__init__()
            self.out_size = out_size
            self.projs = nn.ModuleList([nn.Sequential(nn.Linear(embed_dim, ch), nn.GELU())
                                        for _ in range(4)])
            self.res = nn.ModuleList([ResBlock(ch) for _ in range(4)])
            self.ups = nn.ModuleList([nn.ConvTranspose2d(ch, ch, 2, stride=2, bias=False)
                                      for _ in range(4)])
            self.head = nn.Sequential(nn.Conv2d(ch, 64, 3, padding=1, bias=False),
                                      nn.BatchNorm2d(64), nn.GELU(), nn.Conv2d(64, num_classes, 1))
            self.aux1 = nn.Conv2d(ch, num_classes, 1)
            self.aux2 = nn.Conv2d(ch, num_classes, 1)

        def _reassemble(self, hidden, proj):
            t = hidden[:, 1:]
            b, n, _ = t.shape
            hw = int(math.sqrt(n))
            return proj(t).transpose(1, 2).reshape(b, -1, hw, hw)

        def forward(self, hs):
            f = [self._reassemble(h, self.projs[i]) for i, h in enumerate(hs)]
            x = self.res[3](f[3])
            x = self.ups[3](x)
            x = x + F.interpolate(f[2], size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = self.res[2](x)
            x = self.ups[2](x)
            a1 = self.aux1(x)
            x = x + F.interpolate(f[1], size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = self.res[1](x)
            x = self.ups[1](x)
            a2 = self.aux2(x)
            x = x + F.interpolate(f[0], size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = self.res[0](x)
            x = self.ups[0](x)
            x = self.head(x)
            main = F.interpolate(x, (self.out_size,) * 2, mode="bilinear", align_corners=False)
            return main, a1, a2

    class PULSESeg(nn.Module):
        EXTRACT = [3, 6, 9, 12]

        def __init__(self, img_size=PULSE_IMG_SIZE, config=None):
            super().__init__()
            self.stem = nn.Conv2d(3, 3, 1, bias=False)
            self.vit = Dinov2Model(config if config is not None else make_config())
            self.decoder = DPTDecoderDS(self.vit.config.hidden_size, 256, PULSE_NUM_CLASSES, img_size)

        def forward(self, x):
            x = self.stem(x)
            out = self.vit(pixel_values=x, output_hidden_states=True)
            hs = [out.hidden_states[i] for i in self.EXTRACT]
            return self.decoder(hs)

    return PULSESeg, make_config


def load_pulse_predictor(ctl, weights, fold=None, flip_average=True):
    """Load the PULSE checkpoint(s) (all folds = ensemble, or one fold) onto the GPU/CPU."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for PULSE (pip install torch).") from exc
    try:
        PULSESeg, make_config = get_pulse_model_class()
    except ImportError as exc:
        raise ImportError(
            f"The 'transformers' package could not be imported ({exc}). Install it with:\n"
            "  python -m pip install transformers\n"
            "PULSE uses it for its DINOv2 backbone.") from exc

    paths = find_pulse_checkpoints(weights, fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctl.log(f"Loading {len(paths)} PULSE checkpoint(s) onto {device}...")
    models = []
    for path in paths:
        ctl.check()
        try:
            checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Could not read the PULSE checkpoint {path}: {exc}") from exc
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint \
            else checkpoint
        # the training script kept a second reference to the backbone blocks (self.backbone_blocks),
        # so checkpoints hold every block twice; the copies under 'vit.' are the ones used here
        state = {k: v for k, v in state.items() if not k.startswith("backbone_blocks.")}
        model = PULSESeg(PULSE_IMG_SIZE, make_config(False))
        try:
            model.load_state_dict(state)
        except RuntimeError as first_error:
            # the built-in DINOv2 settings did not match: retry with the published backbone config
            try:
                model = PULSESeg(PULSE_IMG_SIZE, make_config(True))
                model.load_state_dict(state)
            except Exception as second_error:  # noqa: BLE001
                raise RuntimeError(
                    f"The weights {path.name} do not fit the PULSE network.\n"
                    f"With built-in settings: {str(first_error)[:400]}\n"
                    f"With the Hugging Face config: {str(second_error)[:400]}") from second_error
        model.to(device)
        model.eval()
        models.append(model)
        ctl.log(f"  loaded {path}")
    predictor = PulsePredictor(torch, models, device, flip_average)
    predictor.n_models = len(models)
    return predictor


def _store_phase_prediction(ordered, images, prediction, orientation, keep_largest):
    """Write a network label volume (x, y, z) back into the per-slice records as LV masks."""
    slice_labels = [apply_orientation(prediction[..., k].T, orientation, inverse=True)
                    for k in range(len(ordered))]
    for record, image, mask in zip(ordered, images, slice_labels):
        if mask.shape != image.shape:
            raise ValueError(f"Prediction {mask.shape} does not match image {image.shape}: "
                             f"{record['path']}")
    stack = np.stack(slice_labels, axis=-1)  # (rows, cols, z), still in network label numbers
    outer, inner, labels = cinema_lv_masks(stack, keep_largest)  # PULSE and CineMA number the LV alike
    rv = (stack == CINEMA_RV).astype(np.uint8)  # these networks label the RV blood pool only
    for k, record in enumerate(ordered):
        record["outer_mask"] = outer[..., k]
        record["inner_mask"] = inner[..., k]
        record["labels"] = labels[..., k]
        # RV: no separate wall, so outer = inner = the RV mask and the label is 2 (cavity)
        record["rv_outer_mask"] = rv[..., k]
        record["rv_inner_mask"] = rv[..., k]
        record["rv_labels"] = 2 * rv[..., k]


def predict_pulse_masks(ctl, phase_groups, predictor, orientation, reverse_slices, keep_largest):
    """Fill record['outer_mask'], ['inner_mask'] and ['labels'] for every phase with PULSE."""
    total = len(phase_groups)
    ctl.log(f"Segmenting {total} phases with PULSE (orientation: {ORIENTATIONS[orientation]}"
            f"{', slices reversed' if reverse_slices else ''}; "
            f"{predictor.n_models} model(s), {'4 flips' if predictor.flip_average else 'no flips'})...")
    for number, (phase_index, records) in enumerate(sorted(phase_groups.items())):
        ctl.check()
        ordered = slice_order(records)
        if reverse_slices:
            ordered = ordered[::-1]
        images = [read_dicom_image(r["path"])[..., 0] for r in ordered]
        shapes = {a.shape for a in images}
        if len(shapes) != 1:
            raise ValueError(f"Phase {phase_index + 1}: inconsistent image dimensions: {shapes}")
        volume = np.stack([apply_orientation(a, orientation).T for a in images], axis=-1)  # (x,y,z)
        prediction = pulse_volume_labels(volume, predictor)
        _store_phase_prediction(ordered, images, prediction, orientation, keep_largest)
        ctl.progress(number + 1, total)


# ============================================================
# SEGMENT AND SAVE ONE 3D GRID PER PHASE
# ============================================================


def save_phase_grid(ctl, grid_dir, phase_index, records, export_csv, model_name=""):
    records.sort(key=lambda r: (r["slice_coordinate"] is None,
                                r["slice_coordinate"] if r["slice_coordinate"] is not None else 0.0,
                                r["path"].name))

    shapes = {r["labels"].shape for r in records}
    if len(shapes) != 1:
        raise ValueError(f"Phase {phase_index + 1}: inconsistent image dimensions: {shapes}")

    orientations = np.array([r["orientation"] for r in records])
    if not np.allclose(orientations, orientations[0], atol=1e-4):
        raise ValueError(f"Phase {phase_index + 1}: slice orientations differ. "
                         "Resample slices to a common 3D grid before meshing.")

    labels = np.stack([r["labels"] for r in records], axis=0)
    outer_volume = np.stack([r["outer_mask"] for r in records], axis=0)
    inner_volume = np.stack([r["inner_mask"] for r in records], axis=0)
    grid_x, grid_y, grid_z = make_physical_grid(records, labels.shape)

    phase_dir = Path(grid_dir) / f"Phase_{phase_index + 1:02d}"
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
        segmentation_model=np.asarray(str(model_name)),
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

    ctl.log(f"Phase {phase_index + 1:02d}: shape={labels.shape}, slices={len(records)}, "
            f"LV wall voxels={int(np.sum(labels == 1))}, LV cavity voxels={int(np.sum(labels == 2))}")


def save_rv_grid(ctl, grid_dir, phase_index, records, model_name=""):
    """Write <Phase_XX>/rv_3d_grid.npz next to the LV grid (same slices, same coordinates)."""
    records.sort(key=lambda r: (r["slice_coordinate"] is None,
                                r["slice_coordinate"] if r["slice_coordinate"] is not None else 0.0,
                                r["path"].name))
    outer = np.stack([r["rv_outer_mask"] for r in records], axis=0)
    inner = np.stack([r["rv_inner_mask"] for r in records], axis=0)
    labels = np.stack([r["rv_labels"] for r in records], axis=0)
    phase_dir = Path(grid_dir) / f"Phase_{phase_index + 1:02d}"
    lv_file = phase_dir / NPZ_FILENAME
    if lv_file.is_file():
        with np.load(lv_file, allow_pickle=False) as data:
            lv_shape = data["labels"].shape
        if lv_shape != labels.shape:
            raise ValueError(f"the RV masks {labels.shape} do not fit the saved LV grid {lv_shape} "
                             "(different slices); segment the LV again from the same images")
    grid_x, grid_y, grid_z = make_physical_grid(records, labels.shape)
    phase_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        phase_dir / RV_NPZ_FILENAME,
        rv_labels=labels.astype(np.uint8),
        rv_outer_mask=outer.astype(np.uint8),
        rv_inner_mask=inner.astype(np.uint8),
        grid_x_mm=grid_x, grid_y_mm=grid_y, grid_z_mm=grid_z,
        source_files=np.asarray([str(r["path"]) for r in records]),
        slice_positions_mm=np.asarray([r["slice_coordinate"] for r in records], dtype=np.float32),
        trigger_times_ms=np.asarray([r["trigger"] for r in records], dtype=np.float32),
        segmentation_model=np.asarray(str(model_name)),
    )
    ctl.log(f"Phase {phase_index + 1:02d}: RV wall voxels={int(np.sum(labels == 1))}, "
            f"RV cavity voxels={int(np.sum(labels == 2))}")


# ============================================================
# MODEL CHOICE
# ============================================================

MODEL_FCN = "fcn"
MODEL_CINEMA = "cinema"
MODEL_PULSE = "pulse"
MODEL_RULES = "rules"
MODEL_KEYS = (MODEL_FCN, MODEL_CINEMA, MODEL_PULSE, MODEL_RULES)

STRUCTURE_LV, STRUCTURE_RV, STRUCTURE_BOTH = "lv", "rv", "both"
STRUCTURES = (STRUCTURE_LV, STRUCTURE_RV, STRUCTURE_BOTH)
MODEL_LABELS = {
    MODEL_FCN: "FCN",
    MODEL_CINEMA: "CineMA",
    MODEL_PULSE: "PULSE",
    MODEL_RULES: "Rule-Based",
}


def select_gpu(ctl, gpu, framework):
    """Apply the CUDA device chosen on the Setup tab. Only effective before the framework loads."""
    if not gpu.strip():
        return
    if framework in sys.modules:
        ctl.log(f"NOTE: {framework} is already loaded in this session; the GPU setting "
                "only takes effect after restarting the app.")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu.strip()


# ============================================================
# FCN PREDICTION (unchanged logic from the original script)
# ============================================================

def predict_fcn_masks(ctl, all_records, fcn_model, outer_weights, inner_weights,
                      crop_size, batch_size, prefix=""):
    """Fill record['outer_mask'], ['inner_mask'] and ['labels'] with the FCN models.

    With prefix="rv_" the same networks (trained on the RVSC right-ventricle data) fill
    record['rv_outer_mask'], ['rv_inner_mask'] and ['rv_labels'] (1 wall, 2 cavity)."""
    what = "RV " if prefix else "LV "
    input_shape = (crop_size, crop_size, 1)
    ctl.log(f"Loading {what}outer and {what}cavity FCN models...")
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

    outer_predictions = predict(outer_model, 0, f"{what}outer")
    inner_predictions = predict(inner_model, len(images), f"{what}cavity")

    for index, record in enumerate(all_records):
        shape = original_shapes[index]
        outer = prediction_to_mask(outer_predictions[index], shape, reshape)
        inner = prediction_to_mask(inner_predictions[index], shape, reshape)
        inner = inner * outer  # cavity cannot lie outside the outer contour
        myocardium = np.clip(outer.astype(np.int16) - inner.astype(np.int16), 0, 1).astype(np.uint8)
        record[f"{prefix}outer_mask"] = outer
        record[f"{prefix}inner_mask"] = inner
        record[f"{prefix}labels"] = myocardium + 2 * inner  # 0 bg, 1 myocardium/wall, 2 cavity


# ============================================================
# CINEMA PREDICTION (3D foundation model; PyTorch + 'cinema' package, imported on first use)
# ============================================================
# Follows examples/inference/segmentation_sax.py of github.com/mathpluscode/CineMA:
#   - one 3D volume per cardiac phase, array order (x, y, z) with x = image column, y = image row
#   - min-max intensity scaling to 0..1 (MONAI ScaleIntensity), then padding at the end to
#     (192, 192, 16)
#   - output classes: 0 background, 1 right ventricle, 2 myocardium, 3 left ventricle cavity
# Images larger than 192 px are centre-cropped (the example script only pads); volumes with more
# than 16 slices are predicted in windows of 16 slices.

CINEMA_REPO = "mathpluscode/CineMA"
CINEMA_VIEW = "sax"
CINEMA_INPUT_SIZE = (192, 192, 16)
CINEMA_DATASETS = (
    ("acdc", "ACDC"),
    ("mnms", "M&Ms (multi-centre)"),
    ("mnms2", "M&Ms2"),
)
CINEMA_SEEDS = (0, 1, 2)
CINEMA_RV = 1
CINEMA_MYOCARDIUM, CINEMA_CAVITY = 2, 3  # label numbers in the network output

ORIENTATIONS = (
    "As stored in the DICOM",
    "Transpose (swap rows and columns)",
    "Flip rows (up-down)",
    "Flip columns (left-right)",
    "Rotate 90 degrees",
    "Rotate 180 degrees",
    "Rotate 270 degrees",
    "Transpose + rotate 180 degrees",
)


def apply_orientation(array, index, inverse=False):
    """One of the 8 flips/rotations of a 2D array; inverse=True undoes it."""
    a = np.asarray(array)
    if index == 0:
        return a
    if index == 1:
        return a.T
    if index == 2:
        return a[::-1, :]
    if index == 3:
        return a[:, ::-1]
    if index == 4:
        return np.rot90(a, 3 if inverse else 1)
    if index == 5:
        return a[::-1, ::-1]
    if index == 6:
        return np.rot90(a, 1 if inverse else 3)
    if index == 7:
        return a.T[::-1, ::-1]
    raise ValueError(f"Unknown orientation index {index}")


def cinema_scale(volume):
    """Min-max scaling to 0..1 (a constant volume becomes all zeros)."""
    volume = np.asarray(volume, dtype=np.float32)
    low, high = float(volume.min()), float(volume.max())
    if high - low < 1e-8:
        return np.zeros_like(volume)
    return (volume - low) / (high - low)


def _crop_pad_axis(size, target):
    """(source start, source stop, target start) for centre-cropping or end-padding one axis."""
    if size > target:
        start = (size - target) // 2
        return start, start + target, 0
    return 0, size, 0


def cinema_volume_labels(volume, run_model):
    """Label map (x, y, z) for one phase volume of shape (x, y, z).

    run_model(array of shape (192, 192, 16), float32 in 0..1) -> uint8 labels of the same shape.
    """
    volume = np.asarray(volume)
    nx, ny, nz = volume.shape
    size_x, size_y, size_z = CINEMA_INPUT_SIZE
    x0, x1, px = _crop_pad_axis(nx, size_x)
    y0, y1, py = _crop_pad_axis(ny, size_y)

    labels = np.zeros(volume.shape, dtype=np.uint8)
    filled = np.zeros(nz, dtype=bool)
    starts = list(range(0, nz, size_z))
    for start in starts:
        if start + size_z > nz and nz > size_z:
            start = nz - size_z  # last window ends on the last slice (overlaps the previous)
        stop = min(start + size_z, nz)
        window = cinema_scale(volume[x0:x1, y0:y1, start:stop])
        padded = np.zeros(CINEMA_INPUT_SIZE, dtype=np.float32)
        padded[px:px + window.shape[0], py:py + window.shape[1], :window.shape[2]] = window
        predicted = np.asarray(run_model(padded))
        if predicted.shape != CINEMA_INPUT_SIZE:
            raise ValueError(f"CineMA returned shape {predicted.shape}, expected {CINEMA_INPUT_SIZE}")
        part = predicted[px:px + window.shape[0], py:py + window.shape[1], :window.shape[2]]
        for k in range(stop - start):
            if not filled[start + k]:
                labels[x0:x1, y0:y1, start + k] = part[..., k]
                filled[start + k] = True
    return labels


def cinema_lv_masks(prediction, keep_largest=True):
    """CineMA label map -> (outer, inner, labels) in the same convention as the FCN path.

    outer = LV myocardium + LV cavity, inner = LV cavity; the RV label is dropped. With
    keep_largest only the biggest connected LV region of the volume is kept."""
    prediction = np.asarray(prediction)
    outer = np.isin(prediction, (CINEMA_MYOCARDIUM, CINEMA_CAVITY))
    if keep_largest and outer.any():
        regions, count = label_regions(outer)
        if count > 1:
            sizes = np.bincount(regions.ravel())[1:]
            outer = regions == (1 + int(np.argmax(sizes)))
    inner = (prediction == CINEMA_CAVITY) & outer
    myocardium = outer & ~inner
    labels = myocardium.astype(np.uint8) + 2 * inner.astype(np.uint8)
    return outer.astype(np.uint8), inner.astype(np.uint8), labels


class CineMAPredictor:
    """The only place that touches PyTorch: one (192, 192, 16) volume in, label map out."""

    def __init__(self, torch_module, model, device, dtype):
        self.torch = torch_module
        # one network, or a list of them (all seeds): the class probabilities are averaged
        self.models = list(model) if isinstance(model, (list, tuple)) else [model]
        self.model = self.models[0]
        self.n_models = len(self.models)
        self.device = device
        self.dtype = dtype

    def __call__(self, volume):
        torch = self.torch
        tensor = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32))[None, None]
        tensor = tensor.to(device=self.device, dtype=torch.float32)
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype,
                                             enabled=torch.cuda.is_available()):
            if self.n_models == 1:
                logits = self.model({CINEMA_VIEW: tensor})[CINEMA_VIEW]  # (1, 4, x, y, z)
            else:  # average the softmax probabilities of the copies, then take the most likely class
                logits = None
                for model in self.models:
                    out = model({CINEMA_VIEW: tensor})[CINEMA_VIEW].float()
                    probabilities = torch.softmax(out, dim=1)
                    logits = probabilities if logits is None else logits + probabilities
        return torch.argmax(logits, dim=1)[0].to(torch.uint8).cpu().numpy()


def quiet_cinema_logs():
    """Hide the [INFO] lines of the cinema package (cached weights / config, loaded weights);
    warnings and errors are still shown."""
    import logging
    names = ["cinema"] + [name for name in list(logging.root.manager.loggerDict)
                          if name == "cinema" or name.startswith("cinema.")]
    for name in names:
        logging.getLogger(name).setLevel(logging.WARNING)
    try:  # in case the package logs through loguru instead
        from loguru import logger
        logger.disable("cinema")
    except Exception:  # noqa: BLE001
        pass


def load_cinema_predictor(ctl, dataset, seed):
    """Download (first run only; cached afterwards) and load fine-tuned CineMA SAX model(s).

    seed is 0, 1 or 2 for one copy, or None for all three (their probabilities are averaged)."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for CineMA (pip install torch).") from exc
    try:
        from cinema import ConvUNetR
    except ImportError as exc:
        raise ImportError(
            f"The 'cinema' package could not be imported ({exc}). Install it with:\n"
            "  python -m pip install git+https://github.com/mathpluscode/CineMA\n"
            "(its dependencies, e.g. MONAI and safetensors, are listed in the repository)."
        ) from exc

    quiet_cinema_logs()
    folder = f"finetuned/segmentation/{dataset}_{CINEMA_VIEW}"
    seeds = list(CINEMA_SEEDS) if seed is None else [int(seed)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    models = []
    for one_seed in seeds:
        ctl.log(f"Loading CineMA ({dataset}, seed {one_seed}) from {CINEMA_REPO} "
                "- the first run downloads the weights from Hugging Face (internet needed)...")
        try:
            model = ConvUNetR.from_finetuned(
                repo_id=CINEMA_REPO,
                model_filename=f"{folder}/{dataset}_{CINEMA_VIEW}_{one_seed}.safetensors",
                config_filename=f"{folder}/config.yaml",
            )
        except Exception as exc:  # noqa: BLE001 - network, cache and version problems all land here
            raise RuntimeError(
                f"CineMA weights could not be loaded: {exc}\n"
                "Check the internet connection (first run), or that the 'cinema' package is a "
                "recent version.") from exc
        model.eval()
        model.to(device)
        models.append(model)
    ctl.log(f"CineMA ready on {device} ({str(dtype).replace('torch.', '')}), "
            f"{len(models)} model copy/copies.")
    return CineMAPredictor(torch, models if len(models) > 1 else models[0], device, dtype)


def slice_order(records):
    """Slice order used both for the network input and when saving the grid."""
    return sorted(records, key=lambda r: (r["slice_coordinate"] is None,
                                          r["slice_coordinate"] if r["slice_coordinate"] is not None
                                          else 0.0, r["path"].name))


# ============================================================
# EF FROM THE BLOOD-POOL AREA (images only, no network)
# ============================================================
# The heart is found as the place that moves most over the cycle. In every slice and phase the left-
# ventricular cavity is found with rays from its middle to the dark wall (radial_cavity); slices
# that clearly show a contracting round cavity anchor the position, the others are measured around
# a line through the anchors and counted only if they behave like a left ventricle. ED is the largest
# summed area, ES the smallest in the usual end-systole window, and
# EF = (area at ED - area at ES) / area at ED.

EF_ROI_RADIUS_MM = 50.0  # the blood pool is searched this far around the heart
EF_MOTION_SMOOTH_MM = 11.0  # smoothing of the motion map
EF_SEED_AGREE_MM = 25.0  # a slice whose heart position is further than this from the others' median uses the median
EF_ES_FRACTIONS = (0.20, 0.55)  # usual end systole, as a fraction of the cycle after ED
EF_RAYS = 72  # directions in which the wall around the cavity is looked for
EF_RAY_STEP_MM = 0.5
EF_RAY_MAX_MM = 40.0  # no left-ventricular cavity is larger than this (radius)
EF_WALL_RUN_MM = 2.0  # a wall is dark for at least this length along the ray
EF_CENTRE_REACH_MM = 10.0  # a centre that falls on dark tissue moves to the nearest blood within this distance
EF_LOCAL_WALL_LEVEL = 0.35  # the wall is where the brightness falls below this share of the way from the darkest tissue to the local blood
EF_BEYOND_ED_MAX = 1.1  # ... and none may be larger than the cavity at ED by more than this
EF_GROWTH_MAX = 1.5  # moving away from ED, a cavity that grows by more than this between phases has leaked
EF_SHRINK_MARGIN = 0.4  # a slice that is not an anchor may be at most this much bigger (relative to its ED area) than the anchoring slices at the same phase
EF_SEARCH_STEP_MM = 10.0  # a slice whose start finds no cavity is searched on a grid of this spacing ...
EF_SEARCH_REACH = 2  # ... this many steps to each side
EF_OPEN_MAX = 0.35  # a slice is left out when no wall is found in more than this share of the directions
EF_RELIABLE_OPEN = 0.10  # a slice that anchors the heart position has (almost) a closed wall ring
EF_RELIABLE_SPREAD = 0.35  # ... and a roughly round cavity (spread of the radii / mean radius)
EF_RELIABLE_CHANGE = 0.30  # ... whose area changes by at least this much over the cycle
EF_NEIGHBOUR_MAX = 1.25  # a slice may not hold more blood than this times the nearest anchoring slice
EF_CONTRACT_MAX = 0.90  # at ES a counted slice has at most this share of its ED area
EF_MIN_CHANGE = 0.15  # the blood-pool area must change by at least this much over the cycle


def otsu_threshold(values, bins=128):
    """Brightness that best separates dark from bright pixels (Otsu's method)."""
    values = np.asarray(values, dtype=np.float64).ravel()
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-9:
        return high
    counts, edges = np.histogram(values, bins=bins, range=(low, high))
    counts = counts.astype(np.float64)
    centres = 0.5 * (edges[:-1] + edges[1:])
    weight_low = np.cumsum(counts)
    weight_high = counts.sum() - weight_low
    sum_low = np.cumsum(counts * centres)
    mean_low = sum_low / np.maximum(weight_low, 1e-12)
    mean_high = (sum_low[-1] - sum_low) / np.maximum(weight_high, 1e-12)
    between = weight_low * weight_high * (mean_low - mean_high) ** 2
    return float(centres[int(np.argmax(between))])


def _line_through(index, found, row_mm, col_mm, n_slices):
    """Heart position of every slice from a straight line through the positions `found` (rows,
    cols) of the slices numbered `index`. A found position more than EF_SEED_AGREE_MM from the
    line is ignored (the line is fitted again without it). Fewer than 3 points: their median."""
    index = np.asarray(index, dtype=np.float64)
    found = np.asarray(found, dtype=np.float64)
    which = index.astype(int)
    if len(index) < 3:
        return np.tile(np.median(found, axis=0), (n_slices, 1))
    inliers = np.ones(len(index), dtype=bool)
    for _ in range(4):
        coefficients = [np.polyfit(index[inliers], found[inliers, k], 1) for k in (0, 1)]
        fitted = np.stack([np.polyval(c, index) for c in coefficients], axis=1)
        error = np.hypot((found[:, 0] - fitted[:, 0]) * row_mm[which], (found[:, 1] - fitted[:, 1]) * col_mm[which])
        updated = error <= EF_SEED_AGREE_MM
        if updated.sum() < 3 or (updated == inliers).all():
            break
        inliers = updated
    everywhere = np.arange(n_slices, dtype=np.float64)
    return np.stack([np.polyval(c, everywhere) for c in coefficients], axis=1)


def locate_heart(images, pixel_sizes):
    """(row, col) of the beating heart in every slice (a rough position).

    The heart is the place that changes most over the cardiac cycle (fat, chest wall and
    background hardly change). Per slice: the standard deviation of every pixel over the phases,
    smoothed over about 11 mm; the position of its maximum. The slices of a short-axis stack are
    parallel but usually tilted against the image, so the heart drifts from slice to slice: a
    straight line through the positions is fitted, and a slice whose position is more than 25 mm
    from that line (another moving structure) takes the line's position instead."""
    images = np.asarray(images, dtype=np.float32)
    n_phases, n_slices, rows, cols = images.shape
    found = []
    for index in range(n_slices):
        row_mm, col_mm = pixel_sizes[index]
        motion = gaussian_filter(images[:, index].std(axis=0),
                                 sigma=(EF_MOTION_SMOOTH_MM / row_mm, EF_MOTION_SMOOTH_MM / col_mm))
        inside = np.zeros(motion.shape, dtype=bool)  # the image border is not searched
        inside[int(rows * 0.1):max(int(rows * 0.9), int(rows * 0.1) + 1),
               int(cols * 0.1):max(int(cols * 0.9), int(cols * 0.1) + 1)] = True
        found.append(np.unravel_index(int(np.argmax(np.where(inside, motion, 0.0))), motion.shape))
    found = np.asarray(found, dtype=np.float64)
    row_mm = np.array([p[0] for p in pixel_sizes], dtype=np.float64)
    col_mm = np.array([p[1] for p in pixel_sizes], dtype=np.float64)
    line = _line_through(np.arange(n_slices), found, row_mm, col_mm, n_slices)
    seeds = []
    for index in range(n_slices):
        error = math.hypot((found[index, 0] - line[index, 0]) * row_mm[index],
                           (found[index, 1] - line[index, 1]) * col_mm[index])
        seeds.append(tuple(found[index]) if n_slices >= 3 and error <= EF_SEED_AGREE_MM else
                     tuple(line[index]) if n_slices >= 3 else tuple(line[index]))
    return seeds


def _disc_threshold(frames, centre, radius_mm, row_mm, col_mm):
    """One brightness threshold (Otsu) for a slice: from all phases together inside the disc, so the
    cut-off between blood and wall does not wobble from frame to frame."""
    _, rows, cols = frames.shape
    grid_rows, grid_cols = np.mgrid[:rows, :cols]
    disc = np.hypot((grid_rows - centre[0]) * row_mm, (grid_cols - centre[1]) * col_mm) <= radius_mm
    return otsu_threshold(frames[:, disc])


_RAY_ANGLES = np.linspace(0, 2 * np.pi, EF_RAYS, endpoint=False)


def _cast_rays(frame, centre, row_mm, col_mm, threshold):
    """Radius at which each ray from `centre` meets the wall (a dark stretch), and which rays never do."""
    radii = np.arange(EF_RAY_STEP_MM, EF_RAY_MAX_MM + EF_RAY_STEP_MM / 2, EF_RAY_STEP_MM)
    rows = centre[0] + radii[None, :] * np.sin(_RAY_ANGLES)[:, None] / row_mm
    cols = centre[1] + radii[None, :] * np.cos(_RAY_ANGLES)[:, None] / col_mm
    values = map_coordinates(frame, [rows, cols], order=1, mode="constant", cval=0.0)
    dark = (values < threshold).astype(np.int32)
    run = max(int(math.ceil(EF_WALL_RUN_MM / EF_RAY_STEP_MM)), 1)
    total = np.concatenate([np.zeros((EF_RAYS, 1), dtype=np.int32), np.cumsum(dark, axis=1)], axis=1)
    wall = (total[:, run:] - total[:, :-run]) == run
    found = wall.any(axis=1)
    return np.where(found, radii[np.argmax(wall, axis=1)], EF_RAY_MAX_MM), ~found


def radial_cavity(frame, centre, row_mm, col_mm, threshold):
    """The blood cavity around `centre` in one (smoothed) image, found with rays.

    From the centre, rays go out in EF_RAYS directions until each meets the wall (the dark
    myocardium). The cavity is the convex hull of the end points: papillary muscles and
    trabeculae inside the cavity are counted as blood (a ray that stops on them is bridged by its
    neighbours), the right ventricle behind the septum and the fat outside the wall are not
    reached. Rays that never meet a wall (the cavity opens into the atrium or the aorta) get the
    typical radius of the other rays, and no ray may be longer than 1.6 times that, so a gap in
    the septum does not let the cavity run into the right ventricle.
    A centre on dark tissue moves to the nearest blood within 10 mm, none: no cavity (area 0).
    The wall level is the lower of the slice's threshold and a level set from this image itself
    (EF_LOCAL_WALL_LEVEL of the way from the darkest tissue near the heart to the blood brightness at
    the centre): at end systole the small cavity is darker than at end diastole (partial volume with
    trabeculae and papillary muscles), and a threshold made for the bright ED cavity cuts it too small.
    Returns a dict: area_mm2, open_fraction (share of rays without a wall), centre (row, col),
    polygon (hull corners as rows, cols), spread (std / mean of the radii)."""
    rows, cols = frame.shape
    centre = (float(centre[0]), float(centre[1]))
    nothing = {"area_mm2": 0.0, "open_fraction": 0.0, "centre": centre,
               "polygon": np.zeros((0, 2)), "spread": 0.0}
    if not (0 <= centre[0] <= rows - 1 and 0 <= centre[1] <= cols - 1):
        return nothing
    if map_coordinates(frame, [[centre[0]], [centre[1]]], order=1)[0] < threshold:
        reach_rows, reach_cols = int(math.ceil(EF_CENTRE_REACH_MM / row_mm)), int(math.ceil(EF_CENTRE_REACH_MM / col_mm))
        top, left = max(int(round(centre[0])) - reach_rows, 0), max(int(round(centre[1])) - reach_cols, 0)
        window = frame[top:int(round(centre[0])) + reach_rows + 1, left:int(round(centre[1])) + reach_cols + 1]
        grid_rows, grid_cols = np.mgrid[top:top + window.shape[0], left:left + window.shape[1]]
        distance = np.hypot((grid_rows - centre[0]) * row_mm, (grid_cols - centre[1]) * col_mm)
        blood = (window >= threshold) & (distance <= EF_CENTRE_REACH_MM)
        if not blood.any():
            return nothing
        nearest = int(np.argmin(np.where(blood, distance, np.inf)))
        centre = (float(grid_rows.ravel()[nearest]), float(grid_cols.ravel()[nearest]))
    grid_rows, grid_cols = np.mgrid[:rows, :cols]
    near = np.hypot((grid_rows - centre[0]) * row_mm, (grid_cols - centre[1]) * col_mm)
    blood = float(np.percentile(frame[near <= 5.0], 90))
    dark = float(np.percentile(frame[near <= 40.0], 5))
    threshold = min(threshold, dark + EF_LOCAL_WALL_LEVEL * (blood - dark))
    for attempt in range(4):  # every pass starts from the middle of the cavity found by the one before
        radius, is_open = _cast_rays(frame, centre, row_mm, col_mm, threshold)
        if is_open.all():
            return {**nothing, "centre": centre, "open_fraction": 1.0}
        typical = float(np.median(radius[~is_open]))
        radius = np.where(is_open, typical, np.minimum(radius, 1.6 * typical))
        points = np.stack([centre[0] + radius * np.sin(_RAY_ANGLES) / row_mm,
                           centre[1] + radius * np.cos(_RAY_ANGLES) / col_mm], axis=1)
        try:
            hull = ConvexHull(points * np.array([row_mm, col_mm]))
        except Exception:  # noqa: BLE001 - all points on a line: no cavity
            return {**nothing, "centre": centre, "open_fraction": float(is_open.mean())}
        polygon = points[hull.vertices]
        middle = (float(polygon[:, 0].mean()), float(polygon[:, 1].mean()))
        if not (0 <= middle[0] <= rows - 1 and 0 <= middle[1] <= cols - 1):
            break
        moved = math.hypot((middle[0] - centre[0]) * row_mm, (middle[1] - centre[1]) * col_mm)
        centre = middle
        if moved < 1.0:  # settled: the next pass would give the same outline
            break
    return {"area_mm2": float(hull.volume), "open_fraction": float(is_open.mean()), "centre": centre,
            "polygon": polygon, "spread": float(radius.std() / max(radius.mean(), 1e-6))}


def track_cavity(frames, centre, row_mm, col_mm, threshold, start_phase=None):
    """radial_cavity for every phase of one slice, following the cavity through the cycle.

    frames: (phases, rows, cols), smoothed. A first look from `centre` in every phase finds the
    phase with the largest cavity (end diastole). From there the cycle is followed in both
    directions, every phase starting from the cavity centre of the phase before it: the cavity
    shrinks toward its own middle, so the start is always inside it. (Starting every phase from the
    same point loses the small end-systolic cavity when that point has moved onto the wall.)
    A phase in which the cavity is lost counts as 0 and is skipped: the wall is open in more than
    EF_OPEN_MAX of the directions, the area grows by more than EF_GROWTH_MAX against the phase
    before, or it ends up larger than the ED cavity by more than EF_BEYOND_ED_MAX. This is what happens on a basal slice in systole, where the heart's own motion carries
    the valve plane through the slice and the outline would run into the atrium: the LV cavity has
    really left the slice, and the area there is 0, not the atrium's.
    start_phase: the phase to start from (end diastole, known from the anchoring slices); None: the
    phase with the largest cavity. On a slice that gets atrium or vessel into view in systole the
    largest area is a leak, so such slices must start from the known ED.
    Returns the results in phase order."""
    n_phases = frames.shape[0]
    first = [radial_cavity(frames[p], centre, row_mm, col_mm, threshold) for p in range(n_phases)]
    start = int(np.argmax([r["area_mm2"] for r in first])) if start_phase is None else int(start_phase)
    if first[start]["area_mm2"] <= 0:
        return first
    results = list(first)
    forward = [(start + k) % n_phases for k in range(1, n_phases // 2 + 1)]
    backward = [(start - k) % n_phases for k in range(1, (n_phases - 1) // 2 + 1)]
    for order in (forward, backward):
        last_centre, last_area = first[start]["centre"], first[start]["area_mm2"]
        for phase in order:
            found = radial_cavity(frames[phase], last_centre, row_mm, col_mm, threshold)
            lost = (found["area_mm2"] <= 0 or found["open_fraction"] > EF_OPEN_MAX
                    or (last_area > 0 and found["area_mm2"] > EF_GROWTH_MAX * last_area)
                    or found["area_mm2"] > EF_BEYOND_ED_MAX * first[start]["area_mm2"])
            if lost:
                results[phase] = {**found, "area_mm2": 0.0, "polygon": np.zeros((0, 2))}
            else:
                results[phase] = found
                last_centre, last_area = found["centre"], found["area_mm2"]
    return results


def blood_pool_areas(images, pixel_sizes):
    """(areas, centres, leaks, info): blood-pool area (mm^2) per phase and slice, from rays.

    images: (phases, slices, rows, cols); pixel_sizes: (row, col) spacing in mm of each slice.
    1. Every slice is measured with radial_cavity around the motion peak (locate_heart).
    2. (The cavity is followed through the cycle: track_cavity.) Anchoring slices are those that show a left ventricle: a closed wall ring, a round cavity
       that contracts, and an area curve that follows the other anchoring slices. A line through
       their cavity centres gives the centre of the other slices (the stack is tilted), which are
       measured again around it.
    3. The anchoring slices give the first blood-pool curve and with it ED and ES. Every other
       slice is counted only if its wall is closed in at least 65 % of the directions, it contracts
       between ED and ES and it does not hold more blood than the nearest anchoring slice (+25 %).
       Otherwise it is left out (leaks[slice] is True) and info['reasons'][slice] says why.
    centres: cavity centre (row, col) of every slice at its largest area.
    info: reasons, open (phases x slices), polygons[slice][phase], reliable (anchoring slices)."""
    images = np.asarray(images, dtype=np.float32)
    n_phases, n_slices = images.shape[:2]
    smooth = gaussian_filter(images, sigma=(0, 0, 1, 1))
    rough = locate_heart(images, pixel_sizes)
    row_mm = np.array([p[0] for p in pixel_sizes], dtype=np.float64)
    col_mm = np.array([p[1] for p in pixel_sizes], dtype=np.float64)
    thresholds = [_disc_threshold(smooth[:, i], rough[i], EF_ROI_RADIUS_MM, row_mm[i], col_mm[i])
                  for i in range(n_slices)]

    def measure(index, centre, start_phase=None):
        return track_cavity(smooth[:, index], centre, row_mm[index], col_mm[index], thresholds[index], start_phase)

    results = [measure(i, rough[i]) for i in range(n_slices)]

    def curve(index):
        return np.array([r["area_mm2"] for r in results[index]])

    # ---- anchoring slices
    candidates = []
    for index in range(n_slices):
        area = curve(index)
        peak = int(np.argmax(area))
        top = float(area[peak])
        if top <= 0:
            continue
        change = (top - float(area.min())) / top
        cavity = results[index][peak]
        radius_mm = math.sqrt(top / math.pi)
        if (cavity["open_fraction"] <= EF_RELIABLE_OPEN and cavity["spread"] <= EF_RELIABLE_SPREAD
                and change >= EF_RELIABLE_CHANGE and 8.0 <= radius_mm <= 35.0):
            candidates.append(index)
    reliable = list(candidates)
    if len(candidates) >= 2:
        shapes = np.array([curve(i) / curve(i).max() for i in candidates])
        reference = np.median(shapes, axis=0)
        reliable = []
        for index, shape in zip(candidates, shapes):
            if shape.std() > 0 and reference.std() > 0 and float(np.corrcoef(shape, reference)[0, 1]) >= 0.8:
                reliable.append(index)
    reasons = [""] * n_slices
    info = {"reasons": reasons, "reliable": np.zeros(n_slices, dtype=bool), "open": None, "polygons": None}
    if not reliable:
        reasons[:] = ["no round, contracting cavity (left ventricle) found in any slice"] * n_slices
        _fill_info(info, results, n_phases, n_slices)
        centres = [tuple(results[i][int(np.argmax(curve(i)))]["centre"]) for i in range(n_slices)]
        return np.stack([curve(i) for i in range(n_slices)], axis=1), centres, np.ones(n_slices, dtype=bool), info
    info["reliable"][reliable] = True

    # ---- ED and ES from the anchoring slices (the phases at which the others are looked at)
    areas = np.stack([curve(i) for i in range(n_slices)], axis=1)
    signal = areas[:, reliable].sum(axis=1)
    try:
        choice = choose_ed_es(signal)
        ed, es = choice["ed"], choice["es"]
    except ValueError:
        ed, es = int(np.argmax(signal)), int(np.argmin(signal))

    # ---- the other slices, from the anchors outwards. A slice starts from the cavity centre of the
    # nearest slice already found (the left ventricle moves smoothly from slice to slice), or the
    # line through the anchors; if neither gives an LV-like cavity at ED, a grid around the
    # neighbour's centre is searched.
    anchors = np.array([results[i][int(np.argmax(curve(i)))]["centre"] for i in reliable])
    line = _line_through(reliable, anchors, row_mm, col_mm, n_slices)
    found_centre = {i: tuple(results[i][int(np.argmax(curve(i)))]["centre"]) for i in reliable}

    def good_start(index, centre, neighbour_area):
        r = radial_cavity(smooth[ed, index], centre, row_mm[index], col_mm[index], thresholds[index])
        return (r["area_mm2"] > 0 and r["open_fraction"] <= EF_RELIABLE_OPEN and r["spread"] <= EF_RELIABLE_SPREAD
                and 0.4 * neighbour_area <= r["area_mm2"] <= EF_NEIGHBOUR_MAX * neighbour_area)

    no_start = []
    others = sorted((i for i in range(n_slices) if i not in reliable),
                    key=lambda i: min(abs(i - j) for j in reliable))
    for index in others:
        neighbour = min(found_centre, key=lambda j: (abs(j - index), j))
        neighbour_area = areas[ed, neighbour]
        around = found_centre[neighbour]
        candidates = [around, tuple(line[index])]
        start = next((c for c in candidates if good_start(index, c, neighbour_area)), None)
        if start is None and neighbour_area > 0:
            offsets = np.arange(-EF_SEARCH_REACH, EF_SEARCH_REACH + 1) * EF_SEARCH_STEP_MM
            grid = [(around[0] + dr / row_mm[index], around[1] + dc / col_mm[index])
                    for dr in offsets for dc in offsets]
            grid.sort(key=lambda c: math.hypot((c[0] - around[0]) * row_mm[index], (c[1] - around[1]) * col_mm[index]))
            start = next((c for c in grid if good_start(index, c, neighbour_area)), None)
        used_start = start if start is not None else tuple(line[index])
        results[index] = measure(index, used_start, ed)
        # In systole every slice that holds the left ventricle is smaller than at ED, by about as much as
        # the anchoring slices. A tracked region that is still nearly as large is not the LV any more
        # (the base has moved through the slice and the outline sits on the atrium): the cavity has
        # left this slice, so the phase counts as 0 (as for a leak), and the slice stays counted.
        # Only for a slice that does follow the anchoring slices' contraction for some phases: a cavity that never
        # shrinks is no left ventricle (and is left out below, "does not contract").
        ed_area = results[index][ed]["area_mm2"]
        if ed_area > 0 and signal[ed] > 0:
            relative = signal / signal[ed]
            ratio = np.array([r["area_mm2"] for r in results[index]]) / ed_area
            follows = any(phase != ed and relative[phase] <= 0.75 and 0 < ratio[phase] <= relative[phase] + 0.15
                          for phase in range(n_phases))
            if follows:
                for phase in range(n_phases):
                    if phase != ed and ratio[phase] > min(1.15, relative[phase] + EF_SHRINK_MARGIN):
                        results[index][phase] = {**results[index][phase], "area_mm2": 0.0, "polygon": np.zeros((0, 2))}
        areas[:, index] = curve(index)
        if start is None:
            no_start.append(index)
        if start is not None and areas[ed, index] > 0:
            found_centre[index] = tuple(results[index][int(np.argmax(areas[:, index]))]["centre"])

    # ---- judge the others at ED and ES
    for index in range(n_slices):
        if index in reliable:
            continue
        measured = [r["open_fraction"] for r in results[index] if r["area_mm2"] > 0]
        open_share = float(np.median(measured)) if measured else 0.0
        nearest = min(reliable, key=lambda j: abs(j - index))
        if index in no_start:
            reasons[index] = "no cavity with a closed wall ring (left ventricle) found near the neighbouring slice"
        elif open_share > EF_OPEN_MAX:
            reasons[index] = f"wall open in {open_share * 100:.0f} % of the directions (atrium or aorta?)"
        elif max(areas[ed, index], areas[es, index]) < 50.0:
            reasons[index] = "no blood pool at the heart position"
        elif areas[es, index] > EF_CONTRACT_MAX * areas[ed, index]:
            reasons[index] = "does not contract between ED and ES (not the left ventricle)"
        elif areas[ed, index] > EF_NEIGHBOUR_MAX * areas[ed, nearest]:
            reasons[index] = "holds much more blood than the nearest well-measured slice (atrium or right ventricle?)"
    _fill_info(info, results, n_phases, n_slices)
    centres = [tuple(results[i][int(np.argmax(areas[:, i]))]["centre"]) for i in range(n_slices)]
    return areas, centres, np.array([bool(r) for r in reasons]), info


def _fill_info(info, results, n_phases, n_slices):
    info["open"] = np.array([[results[i][p]["open_fraction"] for i in range(n_slices)] for p in range(n_phases)])
    info["polygons"] = [[results[i][p]["polygon"] for p in range(n_phases)] for i in range(n_slices)]


def blood_pool_signal(images, pixel_sizes):
    """(signal, centres): the blood-pool area (mm^2) of every phase, added over the slices that
    are counted (all slices if none is), and the cavity centre of each slice."""
    areas, centres, leaks, _ = blood_pool_areas(images, pixel_sizes)
    use = ~leaks if (~leaks).any() else np.ones_like(leaks)
    return areas[:, use].sum(axis=1), centres


def smooth_signal(signal):
    """3-point moving average (the ends are repeated)."""
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) < 3:
        return signal
    padded = np.concatenate([[signal[0]], signal, [signal[-1]]])
    return (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0


def choose_ed_es(signal, trigger_times_ms=None):
    """ED and ES positions (0-based, in the order of the phases) from the blood-pool signal.

    ED: the frame of the largest blood-pool area (the largest cavity, as the datasets define ED).
    With trigger times a note is added when that frame is far from the R-wave (the start and end
    of the cycle). ES: the smallest area among the frames that lie 20-55 % of a cycle after ED."""
    raw = np.asarray(signal, dtype=np.float64)
    smooth = smooth_signal(raw)
    n = len(smooth)
    if n < 4:
        raise ValueError(f"only {n} phases; at least 4 are needed to find ED and ES")

    def refined(index, pick):
        """The smoothing can shift an extreme by a frame: take the raw extreme next to it."""
        near = [k for k in (index - 1, index, index + 1) if 0 <= k < n]
        return int(pick(near, key=lambda k: raw[k]))

    ed = refined(int(np.argmax(smooth)), max)
    ed_note = ""
    if trigger_times_ms is not None and len(trigger_times_ms) == n:
        times = np.asarray(trigger_times_ms, dtype=np.float64)
        step = float(np.median(np.diff(np.sort(times))))
        cycle = step * n if step > 0 else float(n)
        elapsed = ((times - times[ed]) % cycle) / cycle
        position = ((times[ed] - times.min()) % cycle) / cycle
        if 0.1 < position < 0.9:
            ed_note = (f"the largest blood-pool area is {position * 100:.0f} % into the cycle, "
                       "not near the R-wave; check the ED frame")
    else:
        elapsed = ((np.arange(n) - ed) % n) / n
    allowed = [k for k in range(n) if k != ed and EF_ES_FRACTIONS[0] <= elapsed[k] <= EF_ES_FRACTIONS[1]]
    overall = refined(int(np.argmin(smooth)), min)
    es = refined(min(allowed, key=lambda k: smooth[k]), min) if allowed else overall
    if allowed and es not in allowed:  # the raw neighbour fell outside the window
        es = min(allowed, key=lambda k: smooth[k])
    if es == ed:
        es = (ed + max(n // 3, 1)) % n
    note = ""
    if es != overall:
        note = (f"the smallest blood-pool area is at position {overall}, outside the usual "
                f"end-systole window; position {es} was used")
    top, bottom = float(smooth.max()), float(smooth.min())
    change = 0.0 if top <= 0 else (top - bottom) / top
    return {"ed": int(ed), "es": int(es), "ed_method": "largest blood-pool area", "ed_note": ed_note,
            "es_note": note, "change": change, "smoothed": [float(v) for v in smooth]}


def analyse_blood_pool(ctl, phase_groups):
    """The image-only analysis: blood-pool curve over all slices, ED and ES, and the EF from the
    areas, EF = (area at ED - area at ES) / area at ED. Slices whose patch leaks into another
    chamber or vessel are left out. Raises ValueError when the method failed (flat curve)."""
    phases = sorted(phase_groups)
    ctl.log("\nRule-Based segmentation: choosing ED and ES from the images (all slices)...")
    if len(phases) < 4:
        raise ValueError(f"only {len(phases)} phases")
    ordered_first = slice_order(phase_groups[phases[0]])
    count = len(ordered_first)
    pixel_sizes = [(float(r["pixel_spacing"][0]), float(r["pixel_spacing"][1])) for r in ordered_first]
    images = []
    for phase in phases:
        ctl.check()
        ordered = slice_order(phase_groups[phase])
        if len(ordered) != count:
            raise ValueError(f"phase {phase} has {len(ordered)} slices, the first has {count}")
        images.append([read_dicom_image(r["path"])[..., 0] for r in ordered])
    if len({a.shape for phase_images in images for a in phase_images}) != 1:
        raise ValueError("the images have different dimensions")
    triggers = [float(np.mean([r["trigger"] for r in phase_groups[phase]])) for phase in phases]
    return analyse_blood_pool_images(ctl, np.asarray(images, dtype=np.float32), pixel_sizes, triggers, phases)


def analyse_blood_pool_images(ctl, images, pixel_sizes, triggers, phases):
    """analyse_blood_pool for images already in memory: images (phases, slices, rows, cols),
    pixel_sizes (row, col) mm per slice, triggers (ms) and phases (numbers) per phase."""
    count = images.shape[1]
    areas, seeds, leaks, info = blood_pool_areas(images, pixel_sizes)
    if leaks.all():
        raise ValueError(info["reasons"][0] or "no slice shows a round, contracting left-ventricular cavity")
    use = ~leaks
    signal = areas[:, use].sum(axis=1)
    choice = choose_ed_es(signal, triggers)
    if choice["change"] < EF_MIN_CHANGE:
        raise ValueError(
            f"the blood-pool area changes by only {choice['change'] * 100:.0f} % over the cycle "
            f"(at least {EF_MIN_CHANGE * 100:.0f} % expected), so ED and ES cannot be found from "
            "the images.")
    ed_phase, es_phase = phases[choice["ed"]], phases[choice["es"]]
    ed_area, es_area = float(signal[choice["ed"]]), float(signal[choice["es"]])
    ef_area = 100.0 * (ed_area - es_area) / ed_area
    ctl.log(f"ED phase {ed_phase + 1:02d}: {choice['ed_method']}."
            + (f" NOTE: {choice['ed_note']}." if choice["ed_note"] else ""))
    ctl.log(f"ES phase {es_phase + 1:02d}: smallest blood-pool area in the usual end-systole window."
            + (f" NOTE: {choice['es_note']}." if choice["es_note"] else "")
            + f" The area changes by {choice['change'] * 100:.0f} % over the cycle.")
    for index in np.nonzero(leaks)[0]:
        ctl.log(f"NOTE: slice {index + 1} (counted in stack order) left out: {info['reasons'][index]}.")
    return {"phases": [int(p) for p in phases], "choice": choice, "signal": signal, "seeds": seeds,
            "leaks": leaks, "n_slices": count, "n_used": int(use.sum()), "ef_area": ef_area,
            "ed_phase": int(ed_phase), "es_phase": int(es_phase), 
            "images": images, "pixel_sizes": pixel_sizes,
            "areas": areas, "info": info}


def polygon_mask(polygon, rows, cols):
    """Boolean (rows, cols) mask of a convex polygon (corners as (row, col), in order)."""
    mask = np.zeros((rows, cols), dtype=bool)
    polygon = np.asarray(polygon, dtype=np.float64)
    if len(polygon) < 3:
        return mask
    top, bottom = max(int(np.floor(polygon[:, 0].min())), 0), min(int(np.ceil(polygon[:, 0].max())) + 1, rows)
    left, right = max(int(np.floor(polygon[:, 1].min())), 0), min(int(np.ceil(polygon[:, 1].max())) + 1, cols)
    if bottom <= top or right <= left:
        return mask
    grid_rows, grid_cols = np.mgrid[top:bottom, left:right]
    centre = polygon.mean(axis=0)
    inside = np.ones(grid_rows.shape, dtype=bool)
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = (end[1] - start[1], end[0] - start[0])
        side = np.sign(edge[0] * (centre[0] - start[0]) - edge[1] * (centre[1] - start[1])) or 1.0
        cross = edge[0] * (grid_rows - start[0]) - edge[1] * (grid_cols - start[1])
        inside &= cross * side >= -1e-9
    mask[top:bottom, left:right] = inside
    return mask


def predict_rule_masks(ctl, phase_groups, analysis):
    """Fill record['outer_mask'], ['inner_mask'] and ['labels'] for every phase from the ray-based cavity.

    The cavity of every counted slice and phase (outline from analyse_blood_pool) becomes the inner
    mask. There is no wall: outer = inner, and the labels are 2 (cavity) only. Slices left out by
    the method, and phases in which the cavity has left a slice, stay empty."""
    phases, leaks = analysis["phases"], analysis["leaks"]
    polygons = analysis["info"]["polygons"]
    rows, cols = analysis["images"].shape[2:]
    for index, phase in enumerate(phases):
        ordered = slice_order(phase_groups[phase])
        for k, record in enumerate(ordered):
            mask = np.zeros((rows, cols), dtype=bool) if leaks[k] else polygon_mask(polygons[k][index], rows, cols)
            record["inner_mask"] = mask.astype(np.uint8)
            record["outer_mask"] = mask.astype(np.uint8)
            record["labels"] = (2 * mask).astype(np.uint8)
        ctl.progress(index + 1, len(phases))


def predict_cinema_masks(ctl, phase_groups, predictor, orientation, reverse_slices, keep_largest,
                         structure=STRUCTURE_LV):
    """Fill record['outer_mask'], ['inner_mask'] and ['labels'] for every phase with CineMA."""
    total = len(phase_groups)
    ctl.log(f"Segmenting {total} phases with CineMA (orientation: {ORIENTATIONS[orientation]}"
            f"{', slices reversed' if reverse_slices else ''})...")
    warned = False
    heart_part = {STRUCTURE_LV: "LV", STRUCTURE_RV: "RV", STRUCTURE_BOTH: "LV and RV"}[structure]
    for number, (phase_index, records) in enumerate(sorted(phase_groups.items())):
        ctl.check()
        ordered = slice_order(records)
        if reverse_slices:
            ordered = ordered[::-1]
        images = [read_dicom_image(r["path"])[..., 0] for r in ordered]
        shapes = {a.shape for a in images}
        if len(shapes) != 1:
            raise ValueError(f"Phase {phase_index + 1}: inconsistent image dimensions: {shapes}")
        rows, cols = images[0].shape
        if (rows > CINEMA_INPUT_SIZE[1] or cols > CINEMA_INPUT_SIZE[0]) and not warned:
            ctl.log(f"NOTE: images are {rows}x{cols} px; CineMA takes 192x192, so the centre of "
                    f"each image is cropped. Check in the 2D Viewer tab that the whole {heart_part} is inside.")
            warned = True
        volume = np.stack([apply_orientation(a, orientation).T for a in images], axis=-1)  # (x,y,z)
        prediction = cinema_volume_labels(volume, predictor)
        _store_phase_prediction(ordered, images, prediction, orientation, keep_largest)
        ctl.progress(number + 1, total)


# ============================================================
# SEGMENT AND SAVE ONE 3D GRID PER PHASE
# ============================================================

def segment_short_axis(ctl, source_dir, grid_dir, model, outer_weights, inner_weights,
                       gpu, crop_size, batch_size, require_sax, export_csv,
                       cinema_dataset="mnms", cinema_seed=0, orientation=0,
                       reverse_slices=False, keep_largest=True,
                       pulse_weights="", pulse_fold=None, pulse_flips=True,
                       structure=STRUCTURE_LV, rv_outer_weights="", rv_inner_weights=""):
    """Segment every SAX image with the chosen model, then write one 3D labelled grid per phase.

    structure: STRUCTURE_LV, STRUCTURE_RV or STRUCTURE_BOTH (LV and RV); each is independent, so the
    RV can be segmented without any LV result (and an existing LV result is left untouched). The FCN gives RV wall + cavity; CineMA and PULSE give the RV cavity only."""
    source_dir, grid_dir = Path(source_dir), Path(grid_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {source_dir}")
    if model not in MODEL_KEYS:
        raise ValueError(f"Unknown model: {model!r}")
    if structure not in STRUCTURES:
        raise ValueError(f"Unknown structure: {structure!r}")
    if model == MODEL_RULES and structure != STRUCTURE_LV:
        raise ValueError("Rule-Based Segmentation gives the left-ventricular cavity only; choose 'Left ventricle (LV)'.")
    do_lv = structure in (STRUCTURE_LV, STRUCTURE_BOTH)
    do_rv = structure in (STRUCTURE_RV, STRUCTURE_BOTH)

    # --- load the framework and model first, so a missing package or weights fails early ---
    if model == MODEL_FCN:
        needed = ((outer_weights, inner_weights) if do_lv else ()) + \
                 ((rv_outer_weights, rv_inner_weights) if do_rv else ())
        for weights in needed:
            if not Path(weights).is_file():
                raise FileNotFoundError(f"Model weights not found: {weights}")
        select_gpu(ctl, gpu, "tensorflow")
        try:
            fcn_model = get_fcn_model_builder()
        except ImportError as exc:
            raise ImportError(
                f"TensorFlow/Keras could not be imported ({exc}). "
                "Install it (pip install tensorflow) to run the FCN."
            ) from exc
        model_name = MODEL_LABELS[model]
    elif model == MODEL_RULES:
        model_name = "Rule-Based Segmentation (blood-pool rays, LV cavity only)"
    elif model == MODEL_PULSE:
        if not str(pulse_weights).strip():
            raise ValueError("PULSE weights folder is not set (Setup tab).")
        select_gpu(ctl, gpu, "torch")
        predictor = load_pulse_predictor(ctl, pulse_weights, pulse_fold, bool(pulse_flips))
        model_name = ("PULSE (5-fold ensemble)" if pulse_fold is None and predictor.n_models > 1
                      else f"PULSE (fold {pulse_fold})" if pulse_fold is not None else "PULSE")
        if not pulse_flips:
            model_name += ", no flip averaging"
    else:
        if cinema_dataset not in dict(CINEMA_DATASETS) or (
                cinema_seed is not None and int(cinema_seed) not in CINEMA_SEEDS):
            raise ValueError(f"Unknown CineMA model: {cinema_dataset!r}, seed {cinema_seed!r}")
        select_gpu(ctl, gpu, "torch")
        seed = None if cinema_seed is None else int(cinema_seed)
        predictor = load_cinema_predictor(ctl, cinema_dataset, seed)
        model_name = (f"CineMA SAX ({dict(CINEMA_DATASETS)[cinema_dataset]}, "
                      + ("all seeds averaged" if seed is None else f"seed {seed}") + ")")

    series = load_short_axis_series(ctl, source_dir, require_sax)
    all_records = [r for records in series.values() for r in records]

    # --- one 3D grid per phase: align by TriggerTime rank within each series ---
    phase_groups = defaultdict(list)
    by_series = defaultdict(list)
    for record in all_records:
        by_series[record["series_uid"]].append(record)
    for images_in_series in by_series.values():
        images_in_series.sort(key=lambda r: (r["trigger"], r["instance"], r["path"].name))
        for phase_index, record in enumerate(images_in_series):
            phase_groups[phase_index].append(record)

    if model == MODEL_FCN:
        if do_lv:
            predict_fcn_masks(ctl, all_records, fcn_model, outer_weights, inner_weights,
                              crop_size, batch_size)
        if do_rv:
            predict_fcn_masks(ctl, all_records, fcn_model, rv_outer_weights, rv_inner_weights,
                              crop_size, batch_size, prefix="rv_")
    elif model == MODEL_RULES:
        try:
            analysis = analyse_blood_pool(ctl, phase_groups)
        except Cancelled:
            raise
        except ValueError as exc:
            raise ValueError(f"Rule-Based Segmentation could not find the left ventricle: {exc}") from exc
        predict_rule_masks(ctl, phase_groups, analysis)
        ctl.log("NOTE: Rule-Based Segmentation has no myocardium: mass, wall thickness and strain "
                "are not available for this result. Slices that the method left out stay empty.")
    elif model == MODEL_PULSE:
        predict_pulse_masks(ctl, phase_groups, predictor, int(orientation),
                            bool(reverse_slices), bool(keep_largest))
    else:
        predict_cinema_masks(ctl, phase_groups, predictor, int(orientation),
                             bool(reverse_slices), bool(keep_largest), structure)

    grid_dir.mkdir(parents=True, exist_ok=True)
    failed_phases = []
    for phase_index, phase_records in sorted(phase_groups.items()):
        ctl.check()
        if len(phase_records) != len(by_series):
            ctl.log(f"WARNING Phase {phase_index + 1:02d}: {len(phase_records)} images "
                    f"for {len(by_series)} series.")
        try:
            if do_lv:
                save_phase_grid(ctl, grid_dir, phase_index, phase_records, export_csv,
                                model_name=model_name)
            if do_rv:
                save_rv_grid(ctl, grid_dir, phase_index, phase_records,
                             model_name=f"{model_name} (RVSC right-ventricle weights)" if model == MODEL_FCN
                             else f"{model_name} (RV cavity)")
        except Exception as exc:  # noqa: BLE001
            failed_phases.append(phase_index)
            ctl.log(f"ERROR Phase {phase_index + 1:02d} not saved: {exc}")

    stale = [p for p in list_phases(grid_dir)
             if do_lv and (grid_dir / f"Phase_{p + 1:02d}" / DISPLACEMENT_FILENAME).is_file()]
    if stale:
        ctl.log("\nNOTE: displacement files from an earlier run exist. They were computed on the "
                "previous segmentation - re-run Displacement.")
    ctl.log("\nSegmentation finished." + (f" Failed phases: {failed_phases}" if failed_phases else ""))
    ctl.log(f"Model: {model_name}")
    ctl.log(f"3D phase grids saved under: {grid_dir}")
    return {"phases": len(phase_groups) - len(failed_phases)}


# ============================================================
# TAB
# ============================================================


def _dark_red(text):
    """Bold dark-red words inside the tab description (rich text)."""
    return f'<span style="color:#8b0000; font-weight:bold;">{text}</span>'


INDENT_PX = 28  # indentation of the rows under 'Global specifications'



def stored_model_family(grid_dir, filename):
    """'FCN', 'CineMA' or 'PULSE' for the result file `filename` found in the phase folders of
    grid_dir (None when there is none or the model was not recorded)."""
    for folder in sorted(Path(grid_dir).glob("Phase_*")):
        file = folder / filename
        if not file.is_file():
            continue
        try:
            with np.load(file, allow_pickle=False) as data:
                name = str(data["segmentation_model"]) if "segmentation_model" in data.files else ""
        except Exception:
            continue
        lowered = name.lower()
        for family in ("cinema", "pulse", "fcn", "rule-based"):
            if family in lowered:
                return MODEL_LABELS[{"cinema": MODEL_CINEMA, "pulse": MODEL_PULSE, "fcn": MODEL_FCN,
                                     "rule-based": MODEL_RULES}[family]]
        return None
    return None


class SegmentTab(TaskTab):
    ORANGE_SETTINGS = True
    FCN_NOTE = ("Built-in FCN: separate outer- and inner-contour networks on a centre crop. "
                "Needs TensorFlow/Keras and the two .h5 weights files from the Setup tab.")
    CINEMA_NOTE = ""  # no description shown for CineMA

    PULSE_NOTE = ("PULSE: 2.5D DINOv2 (ViT-B/14) + DPT network, trained on ACDC only, 256 x 256 px "
                  "per slice with its neighbouring slices as extra channels. Runs all five fold "
                  "models with 4-way flip averaging (slow on CPU). Needs PyTorch, 'transformers' "
                  "(pip install transformers) and the fold weights folder from the Setup tab. "
                  "Check the outlines in the 2D Viewer tab; if they look rotated or mirrored, "
                  "change the image orientation or reverse the slice order and run again.")

    def __init__(self, ctx):
        super().__init__(
            ctx, "Segment the CMRI Data",
            # rich text (the paragraph tag makes Qt treat the whole text as HTML)
            "<p>Labels every short-axis cine image. For both the LV and RV, a 3D grid per cardiac "
            f"phase is written as {_dark_red('lv_3d_grid.npz')} and {_dark_red('rv_3d_grid.npz')}, "
            "respectively.</p>")
        global_header = QLabel("Global Specification")
        global_header.setStyleSheet("font-weight: bold;")  # beats the normal-weight rule of the box
        self.form.addRow(global_header)

        def indented(text):
            label = QLabel(text)
            label.setIndent(INDENT_PX)  # the global rows sit under their bold title
            return label

        self.result_combo = RichComboBox()  # names are bold dark red
        for key in RESULT_KEYS:
            self.result_combo.addItem(slot_name(ctx, key), key)  # the names from the Setup tab
        self.form.addRow(indented("Segment images of patient"), self.result_combo)
        ctx.grid_changed.connect(self.update_slot_names)  # also emitted when a name is edited
        ctx.fields_changed.connect(self.update_slot_names)
        self.update_slot_names()
        self.model_combo = QComboBox()
        self.model_combo.addItems([MODEL_LABELS[key] for key in MODEL_KEYS])
        self.model_combo.setCurrentIndex(MODEL_KEYS.index(MODEL_CINEMA))
        self.model_combo.currentIndexChanged.connect(self._model_changed)
        self.model_combo.setToolTip(
            "FCN, CineMA and PULSE are trained networks.\n"
            "Rule-Based Segmentation uses no network: the left-ventricular blood pool is found "
            "with rays from the middle of the cavity to the dark myocardium (brightness "
            "threshold), slice by slice and phase by phase, and slices that do not show a "
            "contracting left ventricle are left out. It gives the LV cavity only (no wall: no "
            "mass, thickness or strain) and needs bright-blood cines. Its results are saved in the "
            "same grid format, so the 3D Viewer shows volumes and EF from it like from the "
            "networks. Left ventricle only.")
        self.form.addRow(indented("Segmentation model"), self.model_combo)
        self.structure_combo = QComboBox()
        self.structure_combo.addItem("Left ventricle (LV)", STRUCTURE_LV)
        self.structure_combo.addItem("Right ventricle (RV)", STRUCTURE_RV)
        self.structure_combo.addItem("LV and RV", STRUCTURE_BOTH)
        self.structure_combo.currentIndexChanged.connect(self._model_changed)
        self.form.addRow(indented("Structures to segment"), self.structure_combo)

        self.csv_check = QCheckBox("Also export voxel coordinates to CSV")
        self.csv_check.setChecked(True)
        csv_row = QWidget()  # indented like the other global rows
        csv_layout = QHBoxLayout(csv_row)
        csv_layout.setContentsMargins(INDENT_PX, 0, 0, 0)
        csv_layout.addWidget(self.csv_check)
        csv_layout.addStretch()
        self.form.addRow(csv_row)

        model_header = QLabel("AI Model Specification")
        model_header.setStyleSheet("font-weight: bold;")
        self.form.addRow(model_header)

        def indented_check(box):
            row = QWidget()  # a check box row, indented like the others in this section
            layout = QHBoxLayout(row)
            layout.setContentsMargins(INDENT_PX, 0, 0, 0)
            layout.addWidget(box)
            layout.addStretch()
            self.form.addRow(row)

        self.batch_spin = QSpinBox()  # FCN only
        self.batch_spin.setRange(1, 256)
        self.batch_spin.setValue(32)
        self.form.addRow(indented("FCN batch size"), self.batch_spin)
        self.crop_spin = QSpinBox()  # FCN only
        self.crop_spin.setRange(64, 512)
        self.crop_spin.setValue(200)
        self.form.addRow(indented("FCN centre-crop size (px)"), self.crop_spin)

        self.dataset_combo = QComboBox()  # CineMA only
        for key, label in CINEMA_DATASETS:
            self.dataset_combo.addItem(label, key)
        self.dataset_combo.setCurrentIndex(1)
        self.form.addRow(indented("CineMA trained on"), self.dataset_combo)
        self.seed_combo = QComboBox()
        for seed in CINEMA_SEEDS:
            self.seed_combo.addItem(f"Seed {seed}", seed)
        self.seed_combo.addItem("All seeds", None)
        self.form.addRow(indented("CineMA model copy"), self.seed_combo)
        self.orient_combo = QComboBox()  # CineMA only
        self.orient_combo.addItems(list(ORIENTATIONS))
        self.orient_combo.setToolTip(
            "The network may expect a different image orientation than the DICOM array. "
            "The image is transformed for the network and the result transformed back.")
        self.form.addRow(indented("CineMA/PULSE image orientation"), self.orient_combo)
        self.pulse_fold_combo = QComboBox()  # PULSE only; its items follow the Setup-tab weights path
        self.form.addRow(indented("PULSE models"), self.pulse_fold_combo)
        self.pulse_flip_check = QCheckBox("PULSE: average 4 flips (slower, usually smoother)")
        self.pulse_flip_check.setChecked(True)
        indented_check(self.pulse_flip_check)
        self.reverse_check = QCheckBox("CineMA/PULSE: feed the slices in reverse order (apex first)")
        indented_check(self.reverse_check)
        self.keep_check = QCheckBox("CineMA/PULSE: keep only the largest connected LV region")
        self.keep_check.setChecked(True)
        indented_check(self.keep_check)
        self._add_tooltips()
        ctx.fields_changed.connect(self.update_pulse_models)
        ctx.grid_changed.connect(self.update_pulse_models)
        self.update_pulse_models()  # fills the list and calls _model_changed

    def _add_tooltips(self):
        """Hover text for every option, on the caption and on the field."""
        tips = {
            self.batch_spin: "FCN: how many images the network processes at once. A larger value "
                "is faster but uses more memory; it does not change the result.",
            self.crop_spin: "FCN: side of the square window cut from the centre of each image "
                "(in pixels) and given to the network. 200 matches the training of the supplied "
                "weights; the heart should lie inside it.",
            self.dataset_combo: "Dataset the CineMA segmentation head was fine-tuned on:\n"
                "ACDC: Automatic Cardiac Diagnosis Challenge (single centre, healthy and "
                "diseased hearts).\n"
                "M&Ms: Multi-Centre, Multi-Vendor and Multi-Disease Cardiac Image Segmentation "
                "challenge (scanners from several vendors and hospitals).\n"
                "M&Ms2: Multi-Disease, Multi-View and Multi-Centre Right Ventricular "
                "Segmentation in Cardiac MRI challenge.",
            self.seed_combo: "The same network was trained three times on the same data, each time "
                "starting from a different random seed (0, 1 or 2): the random starting values "
                "and data order differ, so the three copies give slightly different outlines. "
                "None is better in general; pick one and keep it for comparable results.\n"
                "'All seeds' runs all three copies and averages their class probabilities "
                "(usually slightly smoother and more stable, about 3 times slower).",
            self.orient_combo: self.orient_combo.toolTip(),
            self.pulse_fold_combo: "PULSE: 'All folds' averages the 5 models trained on different "
                "data splits (best, slowest). A single fold is about 5 times faster but slightly "
                "less stable.",
            self.pulse_flip_check: "PULSE: also predicts on flipped copies of each image and "
                "averages them (test-time augmentation). Smoother outlines, about 4 times slower.",
            self.reverse_check: "CineMA/PULSE: give the slices to the network from apex to base "
                "instead of base to apex. Tick it if the result looks upside down along the "
                "long axis.",
            self.keep_check: "CineMA/PULSE: after segmentation, discard small separate pieces "
                "and keep only the largest connected left-ventricle region in each phase.",
        }
        for widget, text in tips.items():
            widget.setToolTip(text)
            caption = self.form.labelForField(widget)
            if caption is not None:
                caption.setToolTip(text)

    def update_pulse_models(self, *_):
        """List the PULSE models the Weights path of the Setup tab offers: a folder of folds gives
        'All folds' + each fold; one checkpoint (a fold folder or .pth file) gives just that fold."""
        info = pulse_weights_info(self.ctx.pulse_weights)
        self.pulse_info = info
        previous = self.pulse_fold_combo.currentData()
        self.pulse_fold_combo.blockSignals(True)
        self.pulse_fold_combo.clear()
        if info["kind"] == "single":
            fold = info["fold"]
            self.pulse_fold_combo.addItem(
                f"Fold {fold} only (selected on the Setup tab)" if fold is not None
                else "Single checkpoint (selected on the Setup tab)", None)
        else:
            folds = info["folds"] or list(range(5))  # unknown: offer the usual five
            count = info["count"] or 5
            self.pulse_fold_combo.addItem(f"All folds ({count}-model ensemble)", None)
            for fold in folds:
                self.pulse_fold_combo.addItem(f"Fold {fold} only (faster)", fold)
            index = self.pulse_fold_combo.findData(previous) if previous is not None else 0
            self.pulse_fold_combo.setCurrentIndex(max(index, 0))
        self.pulse_fold_combo.blockSignals(False)
        self._model_changed()

    def update_slot_names(self, *_):
        """Show the patient / model names typed on the Setup tab in the 'Segment images of patient' list."""
        for index, key in enumerate(RESULT_KEYS):
            self.result_combo.setItemText(index, slot_name(self.ctx, key))
            self.result_combo.setItemData(index, name_html(slot_name(self.ctx, key)), RICH_ROLE)

    def _set_needed(self, widgets, needed):
        """Enable (needed) or clearly grey out (not needed) these rows, caption included."""
        for widget in widgets:
            widget.setEnabled(needed)
            caption = self.form.labelForField(widget)  # None for the check boxes
            if caption is not None:
                caption.setEnabled(needed)

    def _model_changed(self, *_):
        model = MODEL_KEYS[self.model_combo.currentIndex()]
        self._set_needed((self.crop_spin, self.batch_spin), model == MODEL_FCN)
        self._set_needed((self.dataset_combo, self.seed_combo), model == MODEL_CINEMA)
        self._set_needed((self.pulse_flip_check,), model == MODEL_PULSE)
        # one selected checkpoint leaves nothing to choose, so the list is greyed out then
        self._set_needed((self.pulse_fold_combo,),
                         model == MODEL_PULSE and getattr(self, "pulse_info", {}).get("kind") != "single")
        self._set_needed((self.orient_combo, self.reverse_check, self.keep_check),
                         model not in (MODEL_FCN, MODEL_RULES))
        if model == MODEL_RULES:  # LV cavity only
            if self.structure_combo.currentData() != STRUCTURE_LV:
                self.structure_combo.blockSignals(True)
                self.structure_combo.setCurrentIndex(self.structure_combo.findData(STRUCTURE_LV))
                self.structure_combo.blockSignals(False)
        self._set_needed((self.structure_combo,), model != MODEL_RULES)

    def make_job(self):
        ctx = self.ctx
        model = MODEL_KEYS[self.model_combo.currentIndex()]
        slot = self.result_combo.currentData()  # the slot's own images are segmented
        if not slot_reorg(ctx, slot):
            raise ValueError(f"The re-organised folder of {slot_name(ctx, slot)} is not set. "
                             "Set it on the Setup tab.")
        source = Path(slot_reorg(ctx, slot)) / "SAX"  # the images made by Re-Organise
        if not source.is_dir():
            raise ValueError(f"The re-organised SAX folder of {slot_name(ctx, slot)} was not found:\n"
                             f"{source}\n\nRun Re-Organise for this patient first, and check the "
                             "re-organised folder on the Setup tab.")
        structure = self.structure_combo.currentData()
        if model == MODEL_RULES and structure != STRUCTURE_LV:
            raise ValueError("Rule-Based Segmentation gives the left-ventricular cavity only. "
                             "Choose 'Left ventricle (LV)'.")
        if model == MODEL_FCN:
            wanted = []
            if structure != STRUCTURE_RV:
                wanted += [("Outer weights", ctx.outer_weights), ("Inner weights", ctx.inner_weights)]
            if structure != STRUCTURE_LV:
                wanted += [("RV outer weights", ctx.rv_outer_weights),
                           ("RV inner weights", ctx.rv_inner_weights)]
            for label, path in wanted:
                problem = check_h5_file(path)
                if problem:
                    raise ValueError(f"{label} file: {problem}\n{path}\n\n"
                                     "Set a valid Keras .h5 weights file on the Setup tab.")
            paths = [str(Path(p).resolve()) for _, p in wanted]
            if len(set(paths)) < len(paths):
                raise ValueError("Two of the FCN weights fields point to the same file. "
                                 "Check the outer / inner and LV / RV files on the Setup tab.")

        if model == MODEL_PULSE:
            problem, folds = check_pulse_weights(ctx.pulse_weights)
            if problem:
                raise ValueError(f"PULSE weights: {problem}\n{ctx.pulse_weights}\n\n"
                                 "Set it on the Setup tab (folder with fold_0/best_model.pth ... "
                                 "fold_4/best_model.pth).")
            fold = self.pulse_fold_combo.currentData()  # None for 'All folds' and a single checkpoint
            if fold is not None and folds and fold not in folds:  # only when fold numbers are known
                raise ValueError(f"No checkpoint for fold {fold} in {ctx.pulse_weights}\n"
                                 f"(folds found: {', '.join(map(str, folds))}).")

        target = ctx.result_dir(self.result_combo.currentData())
        if not str(target).strip():
            raise ValueError("The result folder is empty - set it on the Setup tab.")
        Path(target).mkdir(parents=True, exist_ok=True)  # a missing Results folder is created
        folder_exists = Path(target).is_dir()
        if folder_exists and structure != STRUCTURE_BOTH:
            # one model per patient: the other ventricle of this result must come from the same model
            other_name, other_file = (("right", RV_NPZ_FILENAME) if structure == STRUCTURE_LV
                                      else ("left", NPZ_FILENAME))
            used = stored_model_family(target, other_file)
            rules = MODEL_LABELS[MODEL_RULES]
            if used is not None and used != MODEL_LABELS[model] and rules not in (used, MODEL_LABELS[model]):
                this_name = "left" if structure == STRUCTURE_LV else "right"
                raise ValueError(
                    f"The {other_name} ventricle of {slot_name(ctx, slot)} was segmented with {used}, "
                    f"so the {this_name} ventricle cannot be segmented with {MODEL_LABELS[model]}: "
                    "one patient must use one model for both ventricles.\n\n"
                    f"Choose {used}, or choose 'LV and RV' to redo both ventricles with "
                    f"{MODEL_LABELS[model]}, or save to the other result.")
        existing_lv = list_lv_phases(target) if folder_exists and structure != STRUCTURE_RV else []
        existing_rv = list_rv_phases(target) if folder_exists and structure != STRUCTURE_LV else []
        if existing_lv or existing_rv:
            parts = []
            if existing_lv:
                parts.append(f"{len(existing_lv)} left-ventricle phases (displacement files will be "
                             "out of date)")
            if existing_rv:
                parts.append(f"{len(existing_rv)} right-ventricle phases")
            if QMessageBox.question(
                    self, APP_NAME,
                    "These already exist in:\n" + str(target) + "\n\n" + "\n".join(parts)
                    + "\n\nThe " + {STRUCTURE_LV: "left-ventricle", STRUCTURE_RV: "right-ventricle",
                                       STRUCTURE_BOTH: "left- and right-ventricle"}[structure]
                    + " files listed above will be replaced by the new segmentation."
                    + ("" if structure == STRUCTURE_BOTH else
                       "\nThe " + ("right" if structure == STRUCTURE_LV else "left")
                       + " ventricle of this result is not touched.")
                    + "\n\nTo keep the old files, click No. Then, on the Setup tab, type a different "
                    f"results folder for {slot_name(ctx, slot)} (the folder shown above is the one that "
                    "would be overwritten), and run Segment again.\n\nOverwrite the files above?") != QMessageBox.Yes:
                return None

        args = (source, target, model, ctx.outer_weights, ctx.inner_weights,
                ctx.gpu, self.crop_spin.value(), self.batch_spin.value(),
                True,  # only short-axis series are used (is_short_axis)
                self.csv_check.isChecked(),
                self.dataset_combo.currentData(), self.seed_combo.currentData(),
                self.orient_combo.currentIndex(), self.reverse_check.isChecked(),
                self.keep_check.isChecked(),
                ctx.pulse_weights, self.pulse_fold_combo.currentData(),
                self.pulse_flip_check.isChecked(),
                structure, ctx.rv_outer_weights, ctx.rv_inner_weights)
        return lambda ctl: segment_short_axis(ctl, *args)

    def after_success(self, result):
        self.ctx.grid_changed.emit()
