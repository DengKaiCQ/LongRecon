"""Evaluate frame-matched camera-to-world trajectories with evo."""

from pathlib import Path

import numpy as np


def as_pose_array(poses, label):
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or not len(poses) or poses.shape[1:] not in ((3, 4), (4, 4)):
        raise ValueError(f"{label} must have shape (N, 3, 4) or (N, 4, 4), with N > 0")
    if poses.shape[1] == 3:
        homogeneous = np.broadcast_to(np.eye(4), (len(poses), 4, 4)).copy()
        homogeneous[:, :3] = poses
        poses = homogeneous
    if not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError(f"Expected finite homogeneous poses in {label}")
    rotations = poses[:, :3, :3]
    if not is_rotation(rotations):
        raise ValueError(f"Expected proper rotation matrices in {label}")
    return poses


def is_rotation(rotation):
    return np.allclose(rotation @ rotation.swapaxes(-1, -2), np.eye(3), atol=1e-4) and np.allclose(
        np.linalg.det(rotation), 1.0, atol=1e-4
    )


def as_sim3(alignment):
    """Return (R, t, s), the prediction-to-GT Sim(3) in evo's return order."""
    if isinstance(alignment, (tuple, list)) and len(alignment) == 3:
        rotation, translation, scale = alignment
    else:
        matrix = np.asarray(alignment, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError("Sim3_align must be an evo (rotation, translation, scale) tuple or a homogeneous 4x4 matrix")
        scale = np.cbrt(np.linalg.det(matrix[:3, :3]))
        if scale <= 0:
            raise ValueError("Sim3_align must have a positive uniform scale")
        rotation, translation = matrix[:3, :3] / scale, matrix[:3, 3]
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64).ravel()
    scale = float(scale)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all() or not is_rotation(rotation):
        raise ValueError("Sim3_align must contain a proper rotation and uniform scale")
    if translation.shape != (3,) or not np.isfinite(translation).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Sim3_align must contain a finite translation and positive scale")
    return rotation, translation, scale


def aligned_paths(gt_pose, pred_pose, alignment):
    from evo.core import lie_algebra
    from evo.core.trajectory import PosePath3D

    reference = PosePath3D(poses_se3=gt_pose.copy())
    prediction = PosePath3D(poses_se3=pred_pose.copy())
    if alignment is None:
        alignment = as_sim3(prediction.align(reference, correct_scale=True))
    else:
        rotation, translation, scale = alignment
        prediction.scale(scale)
        prediction.transform(lie_algebra.se3(rotation, translation))
    return reference, prediction, alignment


class PoseEval:
    """Score paired camera-to-world poses in input order.

    gt_pose and pred_pose are T_wc (C2W) matrices of shape (N, 4, 4) or
    (N, 3, 4). Each pose maps x_cam to x_world = R_wc @ x_cam + t_wc, with
    t_wc the camera center in that trajectory's world coordinates. Both
    trajectories must use the same camera axes. Invert T_cw (W2C) before
    calling this class.
    Sim3_align maps predicted world coordinates into the GT world as s R x + t.
    It may be passed in evo's (R, t, s) order or as a homogeneous 4x4 matrix.
    The alignment used by evaluate() is also available as self.sim3_align.
    """

    def __init__(self, gt_pose, pred_pose, txt_out_path=None, Sim3_align=None):
        self.gt_pose = as_pose_array(gt_pose, "gt_pose")
        self.pred_pose = as_pose_array(pred_pose, "pred_pose")
        if len(self.gt_pose) != len(self.pred_pose) or len(self.gt_pose) < 2:
            raise ValueError("PoseEval requires equal-length trajectories with at least two matched poses")
        self.txt_out_path = Path(txt_out_path) if txt_out_path is not None else None
        self._input_alignment = as_sim3(Sim3_align) if Sim3_align is not None else None
        self.sim3_align = None

    def evaluate(self, png_3d_path=None, png_2d_path=None):
        """Return pose metrics and save each trajectory view whose path is supplied."""
        from evo.core.metrics import APE, RPE, PoseRelation

        reference, prediction, alignment = aligned_paths(self.gt_pose, self.pred_pose, self._input_alignment)
        metrics = {
            "ate": APE(PoseRelation.translation_part),
            "are": APE(PoseRelation.rotation_angle_deg),
            "rpe": RPE(PoseRelation.translation_part),
            "rpe_rot_deg": RPE(PoseRelation.rotation_angle_deg),
        }
        stats = {}
        for name, metric in metrics.items():
            metric.process_data((reference, prediction))
            stats[name] = metric.get_all_statistics()
        if self.txt_out_path is not None:
            self.txt_out_path.parent.mkdir(parents=True, exist_ok=True)
            lines = ["# ATE and RPE are in meters. ARE and RPE_ROT_DEG are in degrees.\n"]
            for metric, values in stats.items():
                lines.extend(f"{metric.upper()} {key}\t{value:.17g}\n" for key, value in values.items())
            self.txt_out_path.write_text("".join(lines), encoding="utf-8")
        if png_3d_path is not None or png_2d_path is not None:
            _save_trajectory_views(reference, prediction, png_3d_path, png_2d_path)
        self.sim3_align = alignment
        return stats


def _save_trajectory_views(reference, prediction, png_3d_path, png_2d_path):
    from evo.tools import plot
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox

    views = (
        (png_3d_path, plot.PlotMode.xyz, "3D trajectory"),
        (png_2d_path, plot.PlotMode.xy, "XY trajectory"),
    )
    for png_path, mode, title in views:
        if png_path is None:
            continue
        figure = Figure(figsize=(7, 6))
        FigureCanvasAgg(figure)
        axis = plot.prepare_axis(figure, mode)
        if mode == plot.PlotMode.xyz:
            figure.subplots_adjust(right=0.88)  # Leave room for the projected z-axis label.
        plot.traj(axis, mode, reference, style="--", color="0.3", label="Ground truth", alpha=0.7)
        plot.traj(axis, mode, prediction, color="#692059", label="Aligned prediction", alpha=0.7)
        axis.set_title(title)
        if mode == plot.PlotMode.xyz:
            # The 3D projection places labels outside the axes' background.
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            bounds = Bbox.union([
                axis.get_tightbbox(renderer),
                axis.zaxis.label.get_window_extent(renderer),
            ]).padded(14)
            panel = bounds.transformed(figure.transFigure.inverted())
            figure.add_artist(Rectangle(
                (panel.x0, panel.y0), panel.width, panel.height,
                transform=figure.transFigure, facecolor=axis.get_facecolor(),
                edgecolor="none", zorder=-1,
            ))
        path = Path(png_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, format="png", dpi=180)
