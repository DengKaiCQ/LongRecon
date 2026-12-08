"""Build evaluation grids and match depth maps or sparse observations."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from operator import index
from threading import Lock

import numpy as np


PIXEL_GRID_LOCK = Lock()
VGGT_WIDTH = 518
VGGT_PATCH = 14


def inverse_intrinsics(k, label):
    if k.shape[-2:] != (3, 3) or not np.isfinite(k).all() or not np.allclose(
        k[..., 2, :], [0, 0, 1], atol=1e-6
    ):
        raise ValueError(f"Expected finite 3x3 pinhole intrinsics in {label}")
    if np.any(k[..., 0, 0] <= 0) or np.any(k[..., 1, 1] <= 0):
        raise ValueError(f"Expected positive focal lengths in {label}")
    return np.linalg.inv(k)


def intrinsics_loader(intrinsics, frame_count, label):
    if callable(intrinsics):
        return lambda index: inverse_intrinsics(np.asarray(intrinsics(index), dtype=np.float64), label)
    if intrinsics is None:
        raise ValueError(f"{label} is required for depth backprojection")
    k = np.asarray(intrinsics, dtype=np.float64)
    if k.shape == (frame_count, 9):
        k = k.reshape(frame_count, 3, 3)
    if k.shape == (3, 3):
        k = np.broadcast_to(inverse_intrinsics(k, label), (frame_count, 3, 3))
    elif k.shape == (frame_count, 3, 3):
        k = inverse_intrinsics(k, label)
    else:
        raise ValueError(f"{label} must be one 3x3 matrix or one per frame")
    return k.__getitem__


def vggt_resize_and_crop(gt_shape):
    height, width = gt_shape
    resized_height = max(VGGT_PATCH, round(height * (VGGT_WIDTH / width) / VGGT_PATCH) * VGGT_PATCH)
    cropped_height = min(resized_height, VGGT_WIDTH)
    crop_top = (resized_height - cropped_height) // 2
    return resized_height, cropped_height, crop_top


@dataclass(frozen=True)
class PixelGrid:
    size: tuple[int, int]
    gt_x: np.ndarray
    gt_y: np.ndarray
    gt_col: np.ndarray
    gt_row: np.ndarray
    pred_x: np.ndarray
    pred_y: np.ndarray
    pred_col: np.ndarray
    pred_row: np.ndarray
    inside_prediction: np.ndarray


@lru_cache(maxsize=2)
def pixel_grid(gt_shape, pred_shape, stride, resize, offset, roi, eval_size):
    gt_h, gt_w = gt_shape
    pred_h, pred_w = pred_shape
    left, top, width, height = roi or (0, 0, gt_w, gt_h)
    if left + width > gt_w or top + height > gt_h:
        raise ValueError(f"Evaluation ROI is outside the GT image of size {gt_w}x{gt_h}")
    vggt_height, crop_height, crop_top = vggt_resize_and_crop(gt_shape)
    if resize is None and crop_top and pred_shape == (crop_height, VGGT_WIDTH):
        resize = (VGGT_WIDTH, vggt_height)
        offset = (0, -crop_top)
    resize_w, resize_h = resize or (pred_w, pred_h)
    if eval_size is not None:
        eval_w, eval_h = eval_size
        xs = left + (np.arange(eval_w) + 0.5) * width / eval_w - 0.5
        ys = top + (np.arange(eval_h) + 0.5) * height / eval_h - 0.5
    elif stride is not None:
        xs = np.arange(left, left + width, stride)
        ys = np.arange(top, top + height, stride)
    else:
        # Inverse-map the prediction pixel centers to the GT image. Keep their
        # continuous coordinates for ray construction, even when sampling depth.
        xs = (np.arange(pred_w) + 0.5 - offset[0]) * gt_w / resize_w - 0.5
        ys = (np.arange(pred_h) + 0.5 - offset[1]) * gt_h / resize_h - 0.5
        xs = xs[(xs >= left - 0.5) & (xs < left + width - 0.5)]
        ys = ys[(ys >= top - 0.5) & (ys < top + height - 0.5)]
        if not xs.size or not ys.size:
            raise ValueError("The ROI contains no pixels on the prediction grid")
    gt_x, gt_y = np.meshgrid(xs, ys)
    gt_x, gt_y = gt_x.ravel(), gt_y.ravel()
    gt_col = np.floor(gt_x + 0.5).astype(np.intp)
    gt_row = np.floor(gt_y + 0.5).astype(np.intp)

    pred_x = (gt_x + 0.5) * resize_w / gt_w - 0.5 + offset[0]
    pred_y = (gt_y + 0.5) * resize_h / gt_h - 0.5 + offset[1]
    pred_col = np.floor(pred_x + 0.5).astype(np.intp)
    pred_row = np.floor(pred_y + 0.5).astype(np.intp)
    inside = (pred_col >= 0) & (pred_col < pred_w) & (pred_row >= 0) & (pred_row < pred_h)
    return PixelGrid((xs.size, ys.size), gt_x, gt_y, gt_col, gt_row, pred_x, pred_y, pred_col, pred_row, inside)


@dataclass
class Samples:
    grid_key: tuple
    grid: PixelGrid
    indices: np.ndarray
    gt_depth: np.ndarray
    prediction: np.ndarray
    reference_count: int


@dataclass(frozen=True)
class SparsePointFrame:
    """One frame's observations of sparse 3D points.

    pixels_xy is N x 2 in prediction-image coordinates (column, row).
    points_world is N x 3 in the same world frame as pred_pose (before Sim3).
    image_size is (width, height). Use empty (0, 2) and (0, 3) arrays for
    a frame with no observations.
    """

    pixels_xy: np.ndarray
    points_world: np.ndarray
    image_size: tuple[int, int]


def axial_depth(points, pred_pose):
    return (points - pred_pose[:3, 3]) @ pred_pose[:3, 2]


def sparse_observations(frame, pred_pose, max_pred_depth):
    if not isinstance(frame, SparsePointFrame):
        raise ValueError("Expected SparsePointFrame with pixels_xy, points_world and image_size")
    try:
        width, height = map(index, frame.image_size)
    except (TypeError, ValueError) as error:
        raise ValueError("Sparse image_size must be (width, height) in pixels") from error
    if min(width, height) < 1:
        raise ValueError("Sparse image_size must be positive")
    pixels = np.asarray(frame.pixels_xy)
    points = np.asarray(frame.points_world)
    if points.ndim != 2 or points.shape[1] != 3 or pixels.shape != (len(points), 2):
        raise ValueError("Expected sparse pixels_xy and points_world with shapes (N, 2) and (N, 3)")
    if any(not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a) for a in (pixels, points)):
        raise ValueError("Sparse pixels and points must be real-valued")
    if not np.isfinite(pixels).all() or np.any((pixels < -0.5) | (pixels >= np.array([width, height]) - 0.5)):
        raise ValueError("Sparse pixels_xy must lie within the prediction image")
    depth = axial_depth(points, pred_pose)
    valid = np.isfinite(points).all(axis=1) & np.isfinite(depth) & (depth > 0)
    if max_pred_depth is not None:
        valid &= depth <= max_pred_depth
    cols, rows = np.floor(pixels[valid] + 0.5).astype(np.intp).T
    flat = rows * width + cols
    # When observations round to the same pixel, keep the frontmost point.
    order = np.lexsort((depth[valid], flat))
    unique, first = np.unique(flat[order], return_index=True)
    return (height, width), unique, points[valid][order[first]]


def sample_frame(args, gt_depth, prediction, pred_pose, max_pred_depth):
    if args.prediction == "sparse":
        pred_shape, occupied, observed = sparse_observations(prediction, pred_pose, max_pred_depth)
    elif args.prediction == "depth":
        if prediction.ndim == 3 and prediction.shape[-1] == 1:
            prediction = prediction[..., 0]
        if prediction.ndim != 2:
            raise ValueError(f"Expected H x W predicted depth, found {prediction.shape}")
    elif prediction.ndim != 3 or prediction.shape[-1] != 3:
        raise ValueError(f"Expected H x W x 3 world pointmap, found {prediction.shape}")
    if args.prediction != "sparse":
        pred_shape = prediction.shape[:2]
        if min(pred_shape) < 1 or not np.issubdtype(prediction.dtype, np.number) or np.iscomplexobj(prediction):
            raise ValueError("Prediction must be nonempty and real-valued")
    grid_key = (gt_depth.shape, pred_shape)
    # The first frames can arrive together. Build each cached grid once.
    with PIXEL_GRID_LOCK:
        grid = pixel_grid(
            *grid_key, args.pixel_stride,
            tuple(args.resize) if args.resize else None, tuple(args.offset),
            tuple(args.roi) if args.roi else None,
            tuple(args.eval_size) if args.eval_size else None,
        )
    gt_z = gt_depth[grid.gt_row, grid.gt_col]
    valid_reference = np.isfinite(gt_z) & (gt_z > 0)
    if args.max_gt_depth is not None:
        valid_reference &= gt_z <= args.max_gt_depth
    reference_count = int(np.count_nonzero(valid_reference))
    selected = np.flatnonzero(valid_reference & grid.inside_prediction)
    if args.prediction == "sparse":
        flat = grid.pred_row[selected] * pred_shape[1] + grid.pred_col[selected]
        lookup = np.searchsorted(occupied, flat)
        in_bounds = lookup < len(occupied)
        selected, flat, lookup = selected[in_bounds], flat[in_bounds], lookup[in_bounds]
        matched = occupied[lookup] == flat
        selected = selected[matched]
        return Samples(grid_key, grid, selected, gt_z[selected], observed[lookup[matched]], reference_count)
    values = prediction[grid.pred_row[selected], grid.pred_col[selected]]
    if args.prediction == "depth":
        valid_prediction = np.isfinite(values) & (values > 0)
    else:
        valid_prediction = np.isfinite(values).all(axis=1)
    matched = int(np.count_nonzero(valid_prediction))
    if matched != reference_count and not args.allow_missing:
        raise ValueError(
            f"{reference_count-matched} valid GT pixels have no valid prediction. "
            "Check the resize/offset, specify a common --roi, or use --allow-missing to report partial coverage."
        )
    # Range filtering is expected even when every GT pixel has a prediction.
    if args.prediction == "depth":
        pred_z = values
    else:
        selected = selected[valid_prediction]
        values = values[valid_prediction]
        pred_z = axial_depth(values, pred_pose)
        valid_prediction = np.isfinite(pred_z) & (pred_z > 0)
    if max_pred_depth is not None:
        valid_prediction &= pred_z <= max_pred_depth
    selected = selected[valid_prediction]
    return Samples(grid_key, grid, selected, gt_z[selected], values[valid_prediction], reference_count)


def ordered_results(load, frame_count, workers):
    indices = iter(range(frame_count))
    if workers == 1:
        yield from map(load, indices)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(load, index) for index in islice(indices, workers))
        while pending:
            result = pending.popleft().result()
            next_index = next(indices, None)
            if next_index is not None:
                pending.append(pool.submit(load, next_index))
            yield result
