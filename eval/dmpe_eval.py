"""LongRecon Dense Matched-Point Error on frame-matched image observations."""

from contextlib import closing
from datetime import timedelta
import math
from operator import index
from pathlib import Path
import sys
from time import monotonic

import numpy as np

if __package__:
    from .dmpe_utils.geometry import (
        DELTA_1_THRESHOLD, DELTA_1_TOLERANCE, FrameScore, backproject, prediction_to_gt_camera,
    )
    from .dmpe_utils.reporting import write_frame_report, write_reports
    from .dmpe_utils.sampling import (
        VGGT_PATCH, VGGT_WIDTH, SparsePointFrame, intrinsics_loader,
        ordered_results, pixel_grid, sample_frame, vggt_resize_and_crop,
    )
    from .dmpe_utils.torch_backend import TorchBatchScorer, TorchFrame, torch_scores
    from .pose_eval import aligned_paths, as_pose_array, as_sim3
else:
    from dmpe_utils.geometry import (
        DELTA_1_THRESHOLD, DELTA_1_TOLERANCE, FrameScore, backproject, prediction_to_gt_camera,
    )
    from dmpe_utils.reporting import write_frame_report, write_reports
    from dmpe_utils.sampling import (
        VGGT_PATCH, VGGT_WIDTH, SparsePointFrame, intrinsics_loader,
        ordered_results, pixel_grid, sample_frame, vggt_resize_and_crop,
    )
    from dmpe_utils.torch_backend import TorchBatchScorer, TorchFrame, torch_scores
    from pose_eval import aligned_paths, as_pose_array, as_sim3


DEFAULT_MAX_GT_DEPTH_M = 100.0


class DMPE:
    """Evaluate 3D predictions at matched image pixels.

    Poses and alignment:
        Use frame-matched camera-to-world poses, shaped (N, 4, 4) or
        (N, 3, 4), with OpenCV camera axes (+X right, +Y down, +Z forward).
        Sim3_align maps prediction into GT as s * R @ X + t. Supply evo's
        (R, t, s) tuple or a 4x4 matrix, or let evo fit it from the poses.

    Image observations:
        Depth inputs can be sequences or loaders called with a frame index.
        GT depth is in metres, and predicted depth uses pred_pose units.
        Supply intrinsics on the respective input grids. GT is sampled on
        the prediction grid by default. Set target_res=(width, height)
        to evaluate both inputs on a shared grid over the GT image or roi.
        Set prediction="pointmap" for world XYZ maps, or prediction="sparse"
        for SparsePointFrame objects. For masked dense inputs, use
        allow_missing=True. Sparse inputs allow missing pixels by default.

    Metrics:
        Both depths must be in (0, 100] m in the GT camera after alignment
        by default. RMSE and Delta-1 use these matched pairs. A pair passes
        Delta-1 if its 3D error is below 25% of the shorter distance to the
        GT camera. Both metrics return None if no pair qualifies. Coverage
        is the percentage of in-range GT pixels with a qualifying match.
        Set txt_out_path to also write summary and per-frame TXT reports.
    """

    def __init__(
        self,
        gt_depth,                             # (N, H, W) depths in metres, or a per-frame loader.
        gt_pose,                              # (N, 4, 4) or (N, 3, 4) camera-to-world poses.
        pred_depth,                           # Depth (H, W), world XYZ (H, W, 3), or SparsePointFrame per frame.
        pred_pose,                            # Camera-to-world poses matched to gt_pose, in prediction units.
        txt_out_path=None,                    # Optional path for the summary TXT and its per-frame sibling.
        Sim3_align=None,                      # Prediction-to-GT (R, t, s) or 4x4 matrix; None fits with evo.
        *,
        gt_intrinsics,                        # GT image K: shared (3, 3), per-frame (N, 3, 3), or loader(i).
        pred_intrinsics=None,                 # K on the prediction grid; required for prediction="depth".
        prediction="depth",                   # Input format: "depth", "pointmap", or "sparse".
        frame_ids=None,                       # N unique frame labels; defaults to 0, ..., N-1.
        max_gt_depth=DEFAULT_MAX_GT_DEPTH_M,  # Upper axial depth limit for both points, in metres; None disables it.
        target_res=None,                      # Evaluation grid (width, height) over the GT image or ROI.
        eval_size=None,                       # Alias for target_res; supply at most one.
        pixel_stride=None,                    # Sampling step in GT pixels along each axis.
        resize=None,                          # GT resize (width, height) before crop or padding.
        offset=(0, 0),                        # (dx, dy) in resized pixels; negative for crop, positive for padding.
        roi=None,                             # Evaluation region (left, top, width, height) in GT pixels.
        allow_missing=False,                  # Allow absent or invalid dense inputs at valid GT pixels.
        device="numpy",                       # "numpy", or a PyTorch device such as "cpu", "cuda:0", or "mps".
        workers=1,                            # Number of threads loading and preparing frames.
        batch_size=16,                        # Number of frames per PyTorch batch.
        show_progress=True,                   # Print evaluation progress and ETA to stderr.
    ):
        # Validate the matched frames and prepare their input loaders.
        self.gt_pose = as_pose_array(gt_pose, "gt_pose")
        self.pred_pose = as_pose_array(pred_pose, "pred_pose")
        frame_count = len(self.gt_pose)
        if frame_count != len(self.pred_pose):
            raise ValueError("GT and prediction must contain the same number of matched poses")
        for source, label in ((gt_depth, "gt_depth"), (pred_depth, "pred_depth")):
            if not callable(source) and len(source) != frame_count:
                raise ValueError(f"{label} must contain one map per pose")
        if prediction not in ("depth", "pointmap", "sparse"):
            raise ValueError("prediction must be depth, pointmap, or sparse")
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

        # Resolve the evaluation grid independently of the input image sizes.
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
        """Return pixel-weighted RMSE, Delta-1, coverage and counts."""
        if self.txt_out_path is None:
            return self._evaluate()
        return write_reports(self.txt_out_path, self._evaluate)

    def _frame_scores(self, camera_alignment):
        """Load matched frames in order and score them on the selected backend."""
        use_torch = self.device != "numpy"
        if use_torch:
            scorer = TorchBatchScorer(self.device, camera_alignment, self.prediction, self.max_gt_depth)

        def prepare_frame(frame_index):
            try:
                gt_depth = np.asarray(self._gt_depth(frame_index))
                if gt_depth.ndim == 3 and gt_depth.shape[-1] == 1:
                    gt_depth = gt_depth[..., 0]
                if gt_depth.ndim != 2 or min(gt_depth.shape) < 1:
                    raise ValueError("gt_depth frames must be nonempty H x W depth maps")
                prediction = self._pred_depth(frame_index)
                if self.prediction != "sparse":
                    prediction = np.asarray(prediction)
                gt_inverse_k = self._gt_inverse(frame_index)
                pred_inverse_k = self._pred_inverse(frame_index) if self._pred_inverse is not None else None
                gt_pose = self.gt_pose[frame_index]
                pred_pose = self.pred_pose[frame_index]
                if use_torch:
                    samples = sample_frame(self, gt_depth, prediction, pred_pose)
                    return TorchFrame(samples, gt_inverse_k, gt_pose, pred_inverse_k, pred_pose)
                return score_frame(
                    self, gt_depth, prediction, gt_inverse_k, pred_inverse_k, gt_pose, pred_pose, camera_alignment,
                )
            except (OSError, ValueError) as error:
                raise ValueError(f"GT frame {self.frame_ids[frame_index]}: {error}") from error

        with closing(ordered_results(prepare_frame, len(self.frame_ids), self.workers)) as frames:
            if use_torch:
                yield from torch_scores(frames, scorer, self.batch_size)
            else:
                yield from frames

    def _evaluate(self, frame_report=None):
        # Fit one alignment for the whole sequence, then reuse it for every frame.
        sim3 = self._input_alignment
        if sim3 is None:
            _, _, sim3 = aligned_paths(self.gt_pose, self.pred_pose, None)
        rotation, translation, scale = sim3
        camera_alignment = (scale, rotation, translation)

        # Sum pixel counts and errors before computing the sequence-level metrics.
        sum_squared_error = 0.0
        pred_pixels = 0
        reference_pixels = 0
        delta_1_passed_pixels = 0
        scored_frames = 0
        eval_sizes = set()
        frame_count = len(self.frame_ids)
        if self.show_progress:
            print(f"DMPE 0/{frame_count:,} frames | ETA pending", file=sys.stderr, flush=True)
            started = last_update = monotonic()
        with closing(self._frame_scores(camera_alignment)) as scores:
            for completed, score in enumerate(scores, start=1):
                if not math.isfinite(score.squared_error):
                    raise ValueError("Non-finite 3D error after alignment")
                sum_squared_error += score.squared_error
                pred_pixels += score.pred_pixels
                reference_pixels += score.reference_pixels
                delta_1_passed_pixels += score.delta_1_passed_pixels
                scored_frames += bool(score.pred_pixels)
                eval_sizes.add(score.eval_size)
                if frame_report is not None:
                    write_frame_report(frame_report, self.frame_ids[completed - 1], score)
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
        if not reference_pixels:
            raise ValueError("No valid GT pixels to score")

        self.sim3_align = sim3
        return {
            "dmpe_rmse_m": math.sqrt(sum_squared_error / pred_pixels) if pred_pixels else None,
            "dmpe_delta_1": delta_1_passed_pixels / pred_pixels if pred_pixels else None,
            "delta_1_passed_pixels": delta_1_passed_pixels,
            "delta_1_threshold": DELTA_1_THRESHOLD,
            "max_gt_depth_m": self.max_gt_depth,
            "aligned_frames": frame_count,
            "scored_frames": scored_frames,
            "pred_pixels": pred_pixels,
            "reference_pixels": reference_pixels,
            "coverage": pred_pixels / reference_pixels,
            "dmpe_coverage_pct": 100 * pred_pixels / reference_pixels,
            "pixel_stride": self.pixel_stride,
            "eval_size": next(iter(eval_sizes)) if len(eval_sizes) == 1 else None,
            "eval_sizes": sorted(eval_sizes),
            "device": self.device,
            "workers": self.workers,
            "batch_size": self.batch_size if self.device != "numpy" else 1,
            "alignment": {"scale": scale, "rotation": rotation.tolist(), "translation_m": translation.tolist()},
        }


def score_frame(args, gt_depth, prediction, gt_inverse_k, pred_inverse_k, gt_pose, pred_pose, alignment):
    """Compare one frame's matched 3D points in the GT camera frame using NumPy."""
    samples = sample_frame(args, gt_depth, prediction, pred_pose)
    grid = samples.grid
    selected = samples.indices
    if not selected.size:
        return FrameScore(0.0, 0, samples.reference_count, grid.size, 0)

    # Back-project GT depth on the GT image rays.
    reference_xyz = backproject(
        grid.gt_x[selected], grid.gt_y[selected], samples.gt_depth, gt_inverse_k,
    )
    to_gt_camera, camera_offset = prediction_to_gt_camera(gt_pose, pred_pose, alignment)
    if args.prediction == "depth":
        # Depth maps first need back-projection into the prediction camera.
        prediction_camera_xyz = backproject(
            grid.pred_x[selected], grid.pred_y[selected], samples.prediction, pred_inverse_k,
        )
        camera_to_camera = to_gt_camera @ pred_pose[:3, :3]
        predicted_xyz = prediction_camera_xyz @ camera_to_camera.T + camera_offset
    else:
        # Dense pointmaps and sparse observations already supply world XYZ.
        relative_world_xyz = samples.prediction - pred_pose[:3, 3]
        predicted_xyz = relative_world_xyz @ to_gt_camera.T + camera_offset

    # Reference depths were filtered during sampling. Now filter aligned predictions.
    predicted_depth = predicted_xyz[:, 2]
    in_range = np.isfinite(predicted_xyz).all(axis=1) & (predicted_depth > 0)
    if args.max_gt_depth is not None:
        in_range &= predicted_depth <= args.max_gt_depth
    reference_xyz = reference_xyz[in_range]
    predicted_xyz = predicted_xyz[in_range]

    # The GT camera is the origin. Compare squared distances to avoid square roots.
    reference_range_sq = np.einsum("ij,ij->i", reference_xyz, reference_xyz)
    predicted_range_sq = np.einsum("ij,ij->i", predicted_xyz, predicted_xyz)
    delta_1_limit_sq = np.minimum(reference_range_sq, predicted_range_sq) * DELTA_1_TOLERANCE**2
    error_xyz = predicted_xyz - reference_xyz
    error_sq = np.einsum("ij,ij->i", error_xyz, error_xyz)
    return FrameScore(
        squared_error=float(error_sq.sum()),
        pred_pixels=len(predicted_xyz),
        reference_pixels=samples.reference_count,
        eval_size=grid.size,
        delta_1_passed_pixels=int(np.count_nonzero(error_sq < delta_1_limit_sq)),
    )
