"""Evaluate fused world-frame point clouds with bidirectional nearest neighbors."""

from operator import index
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .pose_eval import aligned_paths, as_pose_array, as_sim3
else:
    from pose_eval import aligned_paths, as_pose_array, as_sim3


def as_point_cloud(points, label):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"{label} must have shape (N, 3), with N > 0")
    if points.dtype.kind not in "fiu":
        raise ValueError(f"{label} must contain real-valued coordinates")
    return points


class NearestNeighborGeometry:
    """Evaluate point clouds after prediction-to-GT Sim(3) alignment.

    Pass nonempty finite XYZ arrays in each reconstruction's own world frame.
    GT coordinates are in meters. The poses are frame-matched camera-to-world
    matrices of shape (N, 3, 4) or (N, 4, 4). Invert world-to-camera matrices
    before passing them here.

    Sim3_align can be evo's (R, t, s) tuple or a homogeneous 4x4 matrix. If
    omitted, evo estimates the transform from the corresponding camera centers
    with scale correction. The transform used is exposed as self.sim3_align.

    Acc and Comp summarize directional nearest-neighbor distances by mean
    and RMSE. Each CD is the arithmetic mean of the two directions.
    Queries are exact and batched. A spatial index is held for one direction
    at a time, and query results are reduced immediately.
    """

    def __init__(self, gt_points, gt_pose, pred_points, pred_pose, txt_out_path=None,
                 Sim3_align=None, *, chunk_size=262_144, workers=1):
        self.gt_points = as_point_cloud(gt_points, "gt_points")
        self.pred_points = as_point_cloud(pred_points, "pred_points")
        self.gt_pose = as_pose_array(gt_pose, "gt_pose")
        self.pred_pose = as_pose_array(pred_pose, "pred_pose")
        if len(self.gt_pose) != len(self.pred_pose):
            raise ValueError("gt_pose and pred_pose must have the same number of matched frames")

        self.chunk_size = index(chunk_size)
        self.workers = index(workers)
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.workers != -1 and self.workers < 1:
            raise ValueError("workers must be positive or -1 for all CPU cores")

        self.txt_out_path = Path(txt_out_path) if txt_out_path is not None else None
        self._input_alignment = as_sim3(Sim3_align) if Sim3_align is not None else None
        self.sim3_align = None

    def _alignment(self):
        if self._input_alignment is not None:
            return self._input_alignment

        from evo.core.geometry import GeometryException

        try:
            _, _, alignment = aligned_paths(self.gt_pose, self.pred_pose, None)
        except GeometryException as exc:
            raise ValueError(
                "evo could not fit Sim(3) from the matched camera centers. "
                "Use a nondegenerate trajectory or pass Sim3_align explicitly."
            ) from exc
        return alignment

    def _directional_statistics(self, source, target):
        tree = cKDTree(target)
        sum_distances = 0.0
        sum_squared = 0.0
        for start in range(0, len(source), self.chunk_size):
            batch = slice(start, start + self.chunk_size)
            points = source[batch]
            distances, _ = tree.query(points, workers=self.workers)
            sum_distances += float(distances.sum())
            sum_squared += float(np.dot(distances, distances))
        return sum_distances / len(source), float(np.sqrt(sum_squared / len(source)))

    def evaluate(self):
        """Return the mean and RMSE versions of Acc, Comp, and CD in meters."""
        alignment = self._alignment()
        rotation, translation, scale = alignment
        gt = np.ascontiguousarray(self.gt_points, dtype=np.float64)
        pred = np.empty(self.pred_points.shape, dtype=np.float64)
        scaled_rotation = scale * rotation.T
        for start in range(0, len(pred), self.chunk_size):
            batch = slice(start, start + self.chunk_size)
            np.matmul(self.pred_points[batch], scaled_rotation, out=pred[batch])
            pred[batch] += translation

        acc_mean, acc_rmse = self._directional_statistics(pred, gt)
        comp_mean, comp_rmse = self._directional_statistics(gt, pred)
        result = {
            "acc_mean_m": acc_mean,
            "comp_mean_m": comp_mean,
            "cd_mean_m": (acc_mean + comp_mean) / 2,
            "acc_rmse_m": acc_rmse,
            "comp_rmse_m": comp_rmse,
            "cd_rmse_m": (acc_rmse + comp_rmse) / 2,
        }
        if self.txt_out_path is not None:
            self.txt_out_path.parent.mkdir(parents=True, exist_ok=True)
            headers = "\t".join(result)
            values = "\t".join(f"{value:.17g}" for value in result.values())
            self.txt_out_path.write_text(f"# {headers}\n{values}\n", encoding="utf-8")
        self.sim3_align = alignment
        return result
