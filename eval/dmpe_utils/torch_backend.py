"""Batched DMPE evaluation on PyTorch devices."""

from dataclasses import dataclass

import numpy as np

from .geometry import DELTA_1_TOLERANCE, FrameScore, prediction_to_gt_camera
from .sampling import Samples


@dataclass
class TorchFrame:
    samples: Samples
    gt_inverse_k: np.ndarray
    gt_pose: np.ndarray
    pred_inverse_k: np.ndarray | None
    pred_pose: np.ndarray


class TorchBatchScorer:
    def __init__(self, device, alignment, prediction_type, max_depth):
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
        self.max_depth = max_depth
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
            valid = self.tensor(valid) & torch.isfinite(predicted).all(dim=-1) & (predicted[..., 2] > 0)
            if self.max_depth is not None:
                valid &= predicted[..., 2] <= self.max_depth
            limit_sq = torch.minimum(
                torch.linalg.vector_norm(reference, dim=-1),
                torch.linalg.vector_norm(predicted, dim=-1),
            ).mul_(DELTA_1_TOLERANCE).square_()
            error_sq = predicted.sub_(reference).square_().sum(dim=-1)
            passed = ((error_sq < limit_sq) & valid).sum(dim=1, dtype=torch.int32)
            counts = valid.sum(dim=1, dtype=torch.int32)
            sums = error_sq.masked_fill_(~valid, 0).sum(dim=1)
            sums, passed, counts = sums.cpu().tolist(), passed.cpu().tolist(), counts.cpu().tolist()
        return [
            FrameScore(squared_error, count, frame.samples.reference_count,
                       frame.samples.grid.size, passed_count)
            for frame, squared_error, passed_count, count in zip(frames, sums, passed, counts)
        ]


def torch_scores(frames, scorer, batch_size):
    batch = []
    for frame in frames:
        if batch and (len(batch) == batch_size or frame.samples.grid_key != batch[0].samples.grid_key):
            yield from scorer.score(batch)
            batch.clear()
        batch.append(frame)
    if batch:
        yield from scorer.score(batch)
