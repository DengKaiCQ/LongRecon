"""LongRecon Dense Matched-Point Error on frame-matched depth maps."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from itertools import islice
import math
from operator import index
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

import numpy as np

if __package__:
    from .pose_eval import aligned_paths, as_pose_array, as_sim3
else:
    from pose_eval import aligned_paths, as_pose_array, as_sim3


PIXEL_GRID_LOCK = Lock()
VGGT_WIDTH = 518
VGGT_PATCH = 14
DEFAULT_MAX_GT_DEPTH_M = 100.0
DELTA_1_THRESHOLD = 1.25
DELTA_1_TOLERANCE = DELTA_1_THRESHOLD - 1.0


def inverse_intrinsics(k, label):
    if k.shape[-2:] != (3, 3) or not np.isfinite(k).all() or not np.allclose(
        k[..., 2, :], [0, 0, 1], atol=1e-6
    ):
        raise ValueError(f"Expected finite 3x3 pinhole intrinsics in {label}")
    if np.any(k[..., 0, 0] <= 0) or np.any(k[..., 1, 1] <= 0):
        raise ValueError(f"Expected positive focal lengths in {label}")
    return np.linalg.inv(k)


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


def backproject(x, y, z, inverse_k, pose=None):
    homogeneous = np.column_stack((x, y, np.ones_like(x)))
    camera = (homogeneous @ inverse_k.T) * z[:, None]
    if pose is None:
        return camera
    return camera @ pose[:3, :3].T + pose[:3, 3]


@dataclass
class Samples:
    grid_key: tuple
    grid: PixelGrid
    indices: np.ndarray
    gt_depth: np.ndarray
    prediction: np.ndarray
    reference_count: int


def sample_frame(args, gt_depth, prediction):
    if args.prediction == "depth":
        if prediction.ndim == 3 and prediction.shape[-1] == 1:
            prediction = prediction[..., 0]
        if prediction.ndim != 2:
            raise ValueError(f"Expected H x W predicted depth, found {prediction.shape}")
    elif prediction.ndim != 3 or prediction.shape[-1] != 3:
        raise ValueError(f"Expected H x W x 3 world pointmap, found {prediction.shape}")
    if min(prediction.shape[:2]) < 1 or not np.issubdtype(prediction.dtype, np.number) or np.iscomplexobj(prediction):
        raise ValueError("Prediction must be nonempty and real-valued")
    grid_key = (gt_depth.shape, prediction.shape[:2])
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
    values = prediction[grid.pred_row[selected], grid.pred_col[selected]]
    if args.prediction == "depth":
        valid_prediction = np.isfinite(values) & (values > 0)
    else:
        valid_prediction = np.isfinite(values).all(axis=1)
    selected = selected[valid_prediction]
    if len(selected) != reference_count and not args.allow_missing:
        raise ValueError(
            f"{reference_count-len(selected)} valid GT pixels have no valid prediction. "
            "Check the resize/offset, specify a common --roi, or use --allow-missing to report partial coverage."
        )
    return Samples(grid_key, grid, selected, gt_z[selected], values[valid_prediction], reference_count)


def prediction_to_gt_camera(gt_pose, pred_pose, alignment):
    scale, rotation, translation = alignment
    gt_rotation_inv = gt_pose[:3, :3].T
    to_gt_camera = scale * (gt_rotation_inv @ rotation)
    # Form the relative transform in float64 before projecting any pixels.
    pred_center = pred_pose[:3, 3]
    offset = gt_rotation_inv @ (scale * (rotation @ pred_center) + translation - gt_pose[:3, 3])
    return to_gt_camera, offset


@dataclass(frozen=True)
class FrameScore:
    squared_error: float
    evaluated_pixels: int
    reference_pixels: int
    eval_size: tuple[int, int]
    delta_1_passed_pixels: int


def score_frame(args, gt_depth, prediction, gt_inverse_k, pred_inverse_k, gt_pose, pred_pose, alignment):
    samples = sample_frame(args, gt_depth, prediction)
    grid = samples.grid
    selected = samples.indices
    if not len(selected):
        return FrameScore(0.0, 0, samples.reference_count, grid.size, 0)
    reference = backproject(grid.gt_x[selected], grid.gt_y[selected], samples.gt_depth, gt_inverse_k)
    to_gt_camera, offset = prediction_to_gt_camera(gt_pose, pred_pose, alignment)
    if args.prediction == "depth":
        # Nearest sampling avoids mixing depths across discontinuities. Backproject
        # on the prediction-camera ray through the evaluation pixel center.
        predicted = backproject(grid.pred_x[selected], grid.pred_y[selected], samples.prediction, pred_inverse_k)
        predicted = predicted @ (to_gt_camera @ pred_pose[:3, :3]).T + offset
    else:
        predicted = (samples.prediction - pred_pose[:3, 3]) @ to_gt_camera.T + offset

    reference_sq = np.einsum("ij,ij->i", reference, reference)
    predicted_sq = np.einsum("ij,ij->i", predicted, predicted)
    limit_sq = np.minimum(reference_sq, predicted_sq) * DELTA_1_TOLERANCE**2
    error = predicted - reference
    error_sq = np.einsum("ij,ij->i", error, error)
    return FrameScore(float(error_sq.sum()), len(selected), samples.reference_count, grid.size,
                      int(np.count_nonzero(error_sq < limit_sq)))


@dataclass
class TorchFrame:
    samples: Samples
    gt_inverse_k: np.ndarray
    gt_pose: np.ndarray
    pred_inverse_k: np.ndarray | None
    pred_pose: np.ndarray


class TorchBatchScorer:
    def __init__(self, device, alignment, prediction_type):
        try:
            import torch
        except ImportError as error:
            raise ImportError("The requested device requires PyTorch") from error
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and (
            not torch.cuda.is_available()
            or (self.device.index is not None and self.device.index >= torch.cuda.device_count())
        ):
            raise ValueError(f"PyTorch cannot access {device}")
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("PyTorch cannot access MPS in this session")
        self.alignment = alignment
        self.is_depth = prediction_type == "depth"
        self.grid_key = None

    def tensor(self, array):
        return self.torch.from_numpy(array).to(self.device)

    def score(self, frames):
        # Frames share the same evaluation grid. Transfer its rays once per shape.
        first = frames[0].samples
        grid = first.grid
        pixel_count = len(grid.gt_x)
        if first.grid_key != self.grid_key:
            ones = np.ones(pixel_count, dtype=np.float32)
            self.gt_uv = self.tensor(np.column_stack((grid.gt_x, grid.gt_y, ones)).astype(np.float32))
            if self.is_depth:
                self.pred_uv = self.tensor(np.column_stack((grid.pred_x, grid.pred_y, ones)).astype(np.float32))
            self.grid_key = first.grid_key

        batch_size = len(frames)
        gt_depth = np.zeros((batch_size, pixel_count), dtype=np.float32)
        pred_shape = gt_depth.shape if self.is_depth else (*gt_depth.shape, 3)
        predicted = np.zeros(pred_shape, dtype=np.float32)
        valid = np.zeros(gt_depth.shape, dtype=np.bool_)
        gt_inverse = np.empty((batch_size, 3, 3), dtype=np.float32)
        pred_linear = np.empty_like(gt_inverse)
        offset = np.empty((batch_size, 3), dtype=np.float32)
        for index, frame in enumerate(frames):
            s = frame.samples
            idx = s.indices
            gt_depth[index, idx] = s.gt_depth
            valid[index, idx] = True
            gt_inverse[index] = frame.gt_inverse_k.T
            to_gt_camera, offset[index] = prediction_to_gt_camera(frame.gt_pose, frame.pred_pose, self.alignment)
            if self.is_depth:
                pred_linear[index] = (to_gt_camera @ frame.pred_pose[:3, :3] @ frame.pred_inverse_k).T
                predicted[index, idx] = s.prediction
            else:
                pred_linear[index] = to_gt_camera.T
                predicted[index, idx] = s.prediction.astype(np.float64) - frame.pred_pose[:3, 3]

        torch = self.torch
        with torch.inference_mode():
            reference = (self.gt_uv @ self.tensor(gt_inverse)).mul_(self.tensor(gt_depth).unsqueeze(-1))
            pred = self.tensor(predicted)
            linear = self.tensor(pred_linear)
            if self.is_depth:
                predicted = (self.pred_uv @ linear).mul_(pred.unsqueeze(-1))
            else:
                predicted = torch.bmm(pred, linear)
            predicted.add_(self.tensor(offset).unsqueeze(1))
            limit_sq = torch.minimum(
                torch.linalg.vector_norm(reference, dim=-1),
                torch.linalg.vector_norm(predicted, dim=-1),
            ).mul_(DELTA_1_TOLERANCE).square_()
            error_sq = predicted.sub_(reference).square_().sum(dim=-1)
            valid = self.tensor(valid)
            passed = ((error_sq < limit_sq) & valid).sum(dim=1, dtype=torch.int32)
            sums = error_sq.masked_fill_(~valid, 0).sum(dim=1)
            sums, passed = sums.cpu().tolist(), passed.cpu().tolist()
        return [
            FrameScore(squared_error, len(frame.samples.indices), frame.samples.reference_count,
                       frame.samples.grid.size, passed_count)
            for frame, squared_error, passed_count in zip(frames, sums, passed)
        ]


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


def torch_scores(frames, scorer, batch_size):
    batch = []
    for frame in frames:
        if batch and (len(batch) == batch_size or frame.samples.grid_key != batch[0].samples.grid_key):
            yield from scorer.score(batch)
            batch.clear()
        batch.append(frame)
    if batch:
        yield from scorer.score(batch)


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


class DMPE:
    """Score paired camera-to-world poses and optical-axis depth maps.

    gt_pose and pred_pose are T_wc (C2W) matrices of shape (N, 4, 4) or
    (N, 3, 4). Each pose maps x_cam to x_world = R_wc @ x_cam + t_wc, with
    t_wc the camera center in world coordinates. Depth backprojection uses
    OpenCV camera axes (+X right, +Y down, +Z forward). Invert T_cw (W2C)
    before calling this class.
    GT depth is in metres, and predicted depth uses the units of pred_pose.
    Depth inputs can be indexed sequences or callables that load one frame by
    index. K matrices are expressed on the respective input image grids.
    By default, GT depth is sampled at the prediction's native pixel centers.
    The standard VGGT prediction grid for LongRecon is 518 x 294 (W x H).
    Set target_res=(width, height) to sample both inputs on a shared grid over
    the GT image or roi. Sampling uses nearest neighbors for depth values and
    continuous coordinates for camera rays. eval_size is an alias for target_res.
    Both metrics use GT pixels with optical-axis depth in (0, 100] metres by
    default. Delta-1 is the fraction of valid GT pixels whose 3D error is less
    than 0.25 times the smaller point-to-GT-camera distance. With allow_missing,
    missing predictions contribute zero passes and still count in the denominator.
    Sim3_align maps prediction into GT as s R x + t, in evo (R, t, s) order
    or as a homogeneous 4x4 matrix. With no supplied alignment, use evo.
    txt_out_path names the optional summary TXT. Its sibling stores per-frame
    statistics. With no output path, evaluate() returns the summary in memory.
    """

    def __init__(self, gt_depth, gt_pose, pred_depth, pred_pose, txt_out_path=None, Sim3_align=None, *,
                 gt_intrinsics, pred_intrinsics=None, prediction="depth", frame_ids=None,
                 max_gt_depth=DEFAULT_MAX_GT_DEPTH_M, target_res=None, eval_size=None, pixel_stride=None,
                 resize=None, offset=(0, 0), roi=None,
                 allow_missing=False, device="numpy", workers=1, batch_size=16, show_progress=False):
        self.gt_pose = as_pose_array(gt_pose, "gt_pose")
        self.pred_pose = as_pose_array(pred_pose, "pred_pose")
        frame_count = len(self.gt_pose)
        if frame_count != len(self.pred_pose):
            raise ValueError("GT and prediction must contain the same number of matched poses")
        for source, label in ((gt_depth, "gt_depth"), (pred_depth, "pred_depth")):
            if not callable(source) and len(source) != frame_count:
                raise ValueError(f"{label} must contain one map per pose")
        if prediction not in ("depth", "pointmap"):
            raise ValueError("prediction must be depth or pointmap")
        self._gt_depth = gt_depth if callable(gt_depth) else gt_depth.__getitem__
        self._pred_depth = pred_depth if callable(pred_depth) else pred_depth.__getitem__
        self._gt_inverse = intrinsics_loader(gt_intrinsics, frame_count, "gt_intrinsics")
        self._pred_inverse = (
            intrinsics_loader(pred_intrinsics, frame_count, "pred_intrinsics") if prediction == "depth" else None
        )
        self.frame_ids = tuple(range(frame_count) if frame_ids is None else frame_ids)
        if len(self.frame_ids) != frame_count or len(set(self.frame_ids)) != frame_count:
            raise ValueError("frame_ids must provide one unique ID per pose")
        if max_gt_depth is not None and (not math.isfinite(max_gt_depth) or max_gt_depth <= 0):
            raise ValueError("max_gt_depth must be positive and finite")
        if workers < 1 or batch_size < 1:
            raise ValueError("workers and batch_size must be positive")
        if pixel_stride is not None and pixel_stride < 1:
            raise ValueError("pixel_stride must be positive")
        if target_res is not None and eval_size is not None:
            raise ValueError("Use only one of target_res and its alias eval_size")
        grid_size = target_res if target_res is not None else eval_size
        if grid_size is not None:
            try:
                grid_size = tuple(map(index, grid_size))
            except TypeError as error:
                raise ValueError("target_res must contain two positive integers (width, height)") from error
            if len(grid_size) != 2 or min(grid_size) < 1:
                raise ValueError("target_res must contain two positive integers (width, height)")
            if pixel_stride not in (None, 1):
                raise ValueError("target_res cannot be combined with a non-unit pixel_stride")
        if resize is not None and (len(resize) != 2 or min(resize) < 1):
            raise ValueError("resize must provide two positive dimensions")
        if len(offset) != 2 or (any(offset) and resize is None):
            raise ValueError("a nonzero crop/pad offset requires resize")
        if roi is not None and (len(roi) != 4 or min(roi[:2]) < 0 or min(roi[2:]) < 1):
            raise ValueError("roi must provide a nonnegative origin and positive dimensions")
        self.txt_out_path = Path(txt_out_path) if txt_out_path is not None else None
        self._input_alignment = as_sim3(Sim3_align) if Sim3_align is not None else None
        self.sim3_align = None
        self.prediction = prediction
        self.max_gt_depth = max_gt_depth
        self.eval_size = grid_size
        self.pixel_stride = pixel_stride
        self.resize, self.offset, self.roi = resize, offset, roi
        self.allow_missing = allow_missing
        self.device, self.workers, self.batch_size = device, workers, batch_size
        self.show_progress = show_progress

    def evaluate(self):
        """Return pixel-weighted RMSE, Delta-1 and counts, with optional TXT reports."""
        path = self.txt_out_path
        if path is None:
            return self._evaluate()
        path.parent.mkdir(parents=True, exist_ok=True)
        per_frame_name = f"{path.stem.removesuffix('_summary')}_per_frame.txt"
        with TemporaryDirectory(prefix=".dmpe-", dir=path.parent) as staging:
            frames = Path(staging) / per_frame_name
            summary = Path(staging) / path.name
            with frames.open("w", encoding="utf-8") as frame_report:
                frame_report.write(
                    "# frame_id\tdmpe_rmse_m\tvalid_pixels\tdmpe_delta_1\tdelta_1_passed_pixels\treference_pixels\n"
                )
                result = self._evaluate(frame_report)
            rmse = result['dmpe_rmse_m'] if result['dmpe_rmse_m'] is not None else math.nan
            summary.write_text(
                "# dmpe_rmse_m\tvalid_pixels\tdmpe_delta_1\tdelta_1_passed_pixels\treference_pixels\n"
                f"{rmse:.17g}\t{result['evaluated_pixels']}\t{result['dmpe_delta_1']:.17g}\t"
                f"{result['delta_1_passed_pixels']}\t{result['reference_pixels']}\n",
                encoding="utf-8",
            )
            frames.replace(path.parent / frames.name)
            summary.replace(path)
        return result

    def _evaluate(self, frame_report=None):
        sim3 = self._input_alignment
        if sim3 is None:
            _, _, sim3 = aligned_paths(self.gt_pose, self.pred_pose, None)
        rotation, translation, scale = sim3
        alignment = scale, rotation, translation
        use_torch = self.device != "numpy"
        scorer = TorchBatchScorer(self.device, alignment, self.prediction) if use_torch else None

        def load(index):
            try:
                gt_depth = np.asarray(self._gt_depth(index))
                if gt_depth.ndim == 3 and gt_depth.shape[-1] == 1:
                    gt_depth = gt_depth[..., 0]
                if gt_depth.ndim != 2 or min(gt_depth.shape) < 1:
                    raise ValueError("gt_depth frames must be nonempty H x W depth maps")
                pred_depth = np.asarray(self._pred_depth(index))
                gt_inverse = self._gt_inverse(index)
                pred_inverse = self._pred_inverse(index) if self._pred_inverse is not None else None
                gt_pose, pred_pose = self.gt_pose[index], self.pred_pose[index]
                if use_torch:
                    return TorchFrame(sample_frame(self, gt_depth, pred_depth), gt_inverse, gt_pose, pred_inverse, pred_pose)
                return score_frame(self, gt_depth, pred_depth, gt_inverse, pred_inverse, gt_pose, pred_pose, alignment)
            except (OSError, ValueError) as error:
                raise ValueError(f"GT frame {self.frame_ids[index]}: {error}") from error

        squared_sum = 0.0
        evaluated_pixels = reference_pixels = scored_frames = delta_1_passed_pixels = 0
        eval_sizes = set()
        frame_count = len(self.frame_ids)
        if self.show_progress:
            print(f"DMPE 0/{frame_count:,} frames | ETA pending", file=sys.stderr, flush=True)
            started = last_update = monotonic()
        frames = ordered_results(load, frame_count, self.workers)
        try:
            scores = torch_scores(frames, scorer, self.batch_size) if use_torch else frames
            for completed, score in enumerate(scores, start=1):
                if not math.isfinite(score.squared_error):
                    raise ValueError("Non-finite 3D error after alignment")
                squared_sum += score.squared_error
                evaluated_pixels += score.evaluated_pixels
                reference_pixels += score.reference_pixels
                delta_1_passed_pixels += score.delta_1_passed_pixels
                scored_frames += bool(score.evaluated_pixels)
                eval_sizes.add(score.eval_size)
                if frame_report is not None:
                    frame_rmse = math.sqrt(score.squared_error / score.evaluated_pixels) if score.evaluated_pixels else math.nan
                    frame_delta = score.delta_1_passed_pixels / score.reference_pixels if score.reference_pixels else math.nan
                    frame_report.write(
                        f"{self.frame_ids[completed - 1]}\t{frame_rmse:.17g}\t{score.evaluated_pixels}\t"
                        f"{frame_delta:.17g}\t{score.delta_1_passed_pixels}\t{score.reference_pixels}\n"
                    )
                if self.show_progress:
                    now = monotonic()
                    if completed == frame_count or now - last_update >= 2:
                        rate = completed / max(now - started, 1e-9)
                        eta = timedelta(seconds=math.ceil((frame_count - completed) / rate))
                        print(
                            f"DMPE {completed:,}/{frame_count:,} frames ({completed / frame_count:.1%})"
                            f" | {rate:.1f} frames/s | ETA {eta}",
                            file=sys.stderr, flush=True,
                        )
                        last_update = now
        finally:
            frames.close()
        if not reference_pixels:
            raise ValueError("No valid GT pixels to score")

        self.sim3_align = sim3
        return {
            "dmpe_rmse_m": math.sqrt(squared_sum / evaluated_pixels) if evaluated_pixels else None,
            "dmpe_delta_1": delta_1_passed_pixels / reference_pixels,
            "delta_1_passed_pixels": delta_1_passed_pixels,
            "delta_1_threshold": DELTA_1_THRESHOLD,
            "max_gt_depth_m": self.max_gt_depth,
            "aligned_frames": frame_count,
            "scored_frames": scored_frames,
            "evaluated_pixels": evaluated_pixels,
            "reference_pixels": reference_pixels,
            "coverage": evaluated_pixels / reference_pixels,
            "pixel_stride": self.pixel_stride,
            "eval_size": next(iter(eval_sizes)) if len(eval_sizes) == 1 else None,
            "eval_sizes": sorted(eval_sizes),
            "device": self.device,
            "workers": self.workers,
            "batch_size": self.batch_size if use_torch else 1,
            "alignment": {"scale": scale, "rotation": rotation.tolist(), "translation_m": translation.tolist()},
        }
