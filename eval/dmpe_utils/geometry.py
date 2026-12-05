"""Camera transforms and per-frame statistics shared by the DMPE backends."""

from dataclasses import dataclass

import numpy as np


DELTA_1_THRESHOLD = 1.25
DELTA_1_TOLERANCE = DELTA_1_THRESHOLD - 1.0


def backproject(x, y, z, inverse_k, pose=None):
    homogeneous = np.column_stack((x, y, np.ones_like(x)))
    camera = (homogeneous @ inverse_k.T) * z[:, None]
    if pose is None:
        return camera
    return camera @ pose[:3, :3].T + pose[:3, 3]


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
    pred_pixels: int
    reference_pixels: int
    eval_size: tuple[int, int]
    delta_1_passed_pixels: int
