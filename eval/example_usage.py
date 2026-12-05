"""Edit the variables below, then run this file to evaluate simulated predictions."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

if __package__:
    from .acc_comp_cd_eval import NearNeighborGeometry
    from .dmpe_eval import DEFAULT_MAX_GT_DEPTH_M, DMPE, backproject, ordered_results, pixel_grid
    from .pose_eval import PoseEval
    from .runtime_res_test_dmpe import GT_DEPTH_SCALE, PredictionGrid, load_sequence
else:
    from acc_comp_cd_eval import NearNeighborGeometry
    from dmpe_eval import DEFAULT_MAX_GT_DEPTH_M, DMPE, backproject, ordered_results, pixel_grid
    from pose_eval import PoseEval
    from runtime_res_test_dmpe import GT_DEPTH_SCALE, PredictionGrid, load_sequence


## Settings
SEQUENCE = Path.home() / "Documents/Dataset/Example/Seq-00-Example"
FRAME_LIMIT = None  # All frames, or an evenly spaced subset of at least 3.
RESOLUTION = (518, 294)  # Width, height
SEED = 42
WORKERS = 8

TRANSLATION_STD_M = 0.15  # Per axis, before scale reduction
ROTATION_STD_DEG = 0.5  # Per axis of the rotation vector
DEPTH_LOG_STD = 0.02  # Per-frame depth scale noise in log space
BLUR_SIGMA_PX = 0.8
MONOCULAR_SCALE = 0.1

POINTS_PER_FRAME = 256
RGB_OUTPUT = None  # Set to a Path to also export resized RGB.
SUMMARY_PATH = Path(__file__).resolve().parents[1] / "benchmark_results/eval_example_summary.json"


## Data preparation and simulated predictions


def read_depth(path):
    # This sequence stores the depth in the EXR red channel (OpenCV returns BGR[A]).
    import cv2

    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise ValueError(f"Could not read depth from {path}")
    if depth.ndim == 3:
        depth = depth[..., 2]
    return depth * GT_DEPTH_SCALE


def simulate_poses(gt_pose, rng):
    prediction = gt_pose.copy()
    prediction[:, :3, 3] += rng.normal(0, TRANSLATION_STD_M, (len(gt_pose), 3))
    rotation_noise = rng.normal(0, np.deg2rad(ROTATION_STD_DEG), (len(gt_pose), 3))
    prediction[:, :3, :3] = gt_pose[:, :3, :3] @ Rotation.from_rotvec(rotation_noise).as_matrix()
    # Scaling both camera translations and depths shrinks the fused cloud.
    prediction[:, :3, 3] *= MONOCULAR_SCALE
    return prediction


def simulate_depth(depth_m, valid, depth_bias):
    perturbed = np.where(valid, depth_m * depth_bias, 0)
    if BLUR_SIGMA_PX:
        # Exclude invalid/out-of-range GT from the filter, including sky sentinel values.
        weight = gaussian_filter(valid.astype(np.float32), BLUR_SIGMA_PX)
        blurred = gaussian_filter(perturbed, BLUR_SIGMA_PX)
        np.divide(blurred, weight, out=perturbed, where=weight > 0)
    return np.where(valid, perturbed * MONOCULAR_SCALE, np.nan)


def export_rgb(sequence, frame_id, output_dir):
    import cv2

    stem = f"image_{frame_id:06d}"
    paths = (
        sequence / folder / f"{stem}{suffix}"
        for folder in ("image_jpg_unzipped", "image_jpg")
        for suffix in (".jpg", ".jpeg")
    )
    source = next((path for path in paths if path.is_file()), None)
    if source is None:
        raise FileNotFoundError(f"Could not find extracted RGB frame {stem}")
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read RGB from {source}")
    resized = cv2.resize(image, RESOLUTION, interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(output_dir / f"{stem}.jpg"), resized):
        raise OSError(f"Could not write resized RGB frame {stem}")


def evaluate(depth_dir):
    width, height = RESOLUTION
    paths, gt_pose, native_k = load_sequence(SEQUENCE, FRAME_LIMIT)
    frame_ids = [int(path.stem.rsplit("_", 1)[1]) for path in paths]
    source_shape = read_depth(paths[0]).shape
    grid = pixel_grid(source_shape, (height, width), None, RESOLUTION, (0, 0), None, None)
    pred_k = PredictionGrid("vggt", RESOLUTION, RESOLUTION).intrinsics(source_shape, native_k)
    inverse_k = np.linalg.inv(pred_k)

    rng = np.random.default_rng(SEED)
    pred_pose = simulate_poses(gt_pose, rng)
    depth_biases = np.exp(rng.normal(0, DEPTH_LOG_STD, len(paths)))

    def prepare(index):
        native_depth = read_depth(paths[index])
        if native_depth.shape != source_shape:
            raise ValueError(f"Unexpected depth shape {native_depth.shape} in {paths[index]}")
        depth = native_depth[grid.gt_row, grid.gt_col].reshape(height, width)
        valid = np.isfinite(depth) & (depth > 0) & (depth <= DEFAULT_MAX_GT_DEPTH_M)
        predicted = simulate_depth(depth, valid, depth_biases[index])
        np.save(depth_dir / f"pred_{index:06d}.npy", predicted)
        if RGB_OUTPUT is not None:
            export_rgb(SEQUENCE, frame_ids[index], RGB_OUTPUT)

        # Each valid depth pixel can contribute one point before sampling.
        pred_valid = np.isfinite(predicted) & (predicted > 0)
        gt_possible = np.count_nonzero(valid)
        pred_possible = np.count_nonzero(pred_valid)
        # Sample the same valid pixels for both clouds to bound the tree sizes.
        candidates = np.flatnonzero(valid & pred_valid)
        frame_rng = np.random.default_rng([SEED, frame_ids[index]])
        chosen = frame_rng.choice(candidates, min(POINTS_PER_FRAME, len(candidates)), replace=False)
        rows, cols = np.divmod(chosen, width)
        gt_xyz = backproject(cols, rows, depth[rows, cols], inverse_k[index], gt_pose[index])
        pred_xyz = backproject(cols, rows, predicted[rows, cols], inverse_k[index], pred_pose[index])
        return gt_xyz, pred_xyz, gt_possible, pred_possible

    if RGB_OUTPUT is not None:
        RGB_OUTPUT.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {len(paths)} frames at {width}x{height}", file=sys.stderr)
    gt_clouds, pred_clouds = [], []
    gt_possible_points = pred_possible_points = 0
    for count, (gt_xyz, pred_xyz, gt_possible, pred_possible) in enumerate(
        ordered_results(prepare, len(paths), WORKERS), 1
    ):
        gt_clouds.append(gt_xyz)
        pred_clouds.append(pred_xyz)
        gt_possible_points += gt_possible
        pred_possible_points += pred_possible
        if count % 300 == 0 or count == len(paths):
            print(f"Prepared {count}/{len(paths)} frames", file=sys.stderr)

    ### ========= See Here for Example Usage ! =========

    ## === Pose evaluation (ATE, ARE, and RPE) ===
    # Both trajectories are frame-matched camera-to-world (T_wc) matrices.
    pose_eval = PoseEval(gt_pose=gt_pose, pred_pose=pred_pose)
    pose = pose_eval.evaluate()
    sim3 = pose_eval.sim3_align  # Reuse this prediction-to-GT transform below.

    ##  === DMPE evaluation (RMSE and delta_1) ===
    # DMPE samples original GT EXR depth on the resized prediction grid.
    dmpe = DMPE(
        gt_depth=lambda i: read_depth(paths[i]),
        gt_pose=gt_pose,
        pred_depth=lambda i: np.load(depth_dir / f"pred_{i:06d}.npy", allow_pickle=False),
        pred_pose=pred_pose,
        gt_intrinsics=native_k,
        pred_intrinsics=pred_k,
        Sim3_align=sim3,
        frame_ids=frame_ids,
        resize=RESOLUTION,
        workers=WORKERS,
        show_progress=True,
    ).evaluate()

    ## === Nearest-neighbor evaluation (Acc, Comp, and CD, both in RMSE and in MEAN) ===
    # The XYZ clouds are in their own world frames. The class applies Sim(3).
    gt_points = np.concatenate(gt_clouds)
    pred_points = np.concatenate(pred_clouds)
    print(f"Scoring fused clouds with {len(gt_points):,} points each", file=sys.stderr)
    geometry = NearNeighborGeometry(
        gt_points=gt_points,
        gt_pose=gt_pose,
        pred_points=pred_points,
        pred_pose=pred_pose,
        Sim3_align=sim3,
        workers=WORKERS,
    ).evaluate()

    ## Summary
    return {
        "sequence": str(SEQUENCE),
        "frames": len(paths),
        "resolution_wh": RESOLUTION,
        "seed": SEED,
        "simulation": {
            "predicted_world_scale": MONOCULAR_SCALE,
            "translation_std_m_per_axis_before_scaling": TRANSLATION_STD_M,
            "rotation_vector_std_deg_per_axis": ROTATION_STD_DEG,
            "depth_log_scale_std_per_frame": DEPTH_LOG_STD,
            "depth_gaussian_sigma_px": BLUR_SIGMA_PX,
            "max_gt_depth_m": DEFAULT_MAX_GT_DEPTH_M,
        },
        "sim3_prediction_to_gt": dmpe["alignment"],
        "pose": {
            "ate_rmse_m": pose["ate"]["rmse"],
            "are_rmse_deg": pose["are"]["rmse"],
            "rpe_translation_rmse_m": pose["rpe"]["rmse"],
            "rpe_rotation_rmse_deg": pose["rpe_rot_deg"]["rmse"],
        },
        "dmpe": {
            **{name: dmpe[name] for name in (
                "dmpe_rmse_m", "dmpe_delta_1", "evaluated_pixels", "reference_pixels",
            )},
            "coverage_%": 100 * dmpe["coverage"],
        },
        "nearest_neighbor": {
            "max_points_per_frame": POINTS_PER_FRAME,
            "points_per_cloud": len(gt_points),
            "gt_points_before_sampling": gt_possible_points,
            "pred_points_before_sampling": pred_possible_points,
            "GT_coverage_%": 100 * len(gt_points) / gt_possible_points,
            "Pred_coverage_%": 100 * len(pred_points) / pred_possible_points,
            **geometry,
        },
    }


def main():
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    with TemporaryDirectory(prefix="longrecon-eval-example-") as depth_dir:
        results = evaluate(Path(depth_dir))

    report = json.dumps(results, indent=2, allow_nan=False)
    print(report)
    if SUMMARY_PATH is not None:
        SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY_PATH.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
