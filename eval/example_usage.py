"""Edit the variables below, then run this file to evaluate simulated predictions."""

import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

if __package__:
    from .acc_comp_cd_eval import NearestNeighborGeometry
    from .dmpe_eval import DEFAULT_MAX_GT_DEPTH_M, DMPE, SparsePointFrame, backproject, ordered_results, pixel_grid
    from .pose_eval import PoseEval
else:
    from acc_comp_cd_eval import NearestNeighborGeometry
    from dmpe_eval import DEFAULT_MAX_GT_DEPTH_M, DMPE, SparsePointFrame, backproject, ordered_results, pixel_grid
    from pose_eval import PoseEval



    ### ====================================================
    ### ========= See Line 200 for Example Usage ! =========
    ### ====================================================


## Settings
SEQUENCE = "/Users/kingdeng/Documents/Dataset/Example/Seq-00-Example"  # Set to your sequence's absolute path.
FRAME_LIMIT = None  # All frames, or an evenly spaced subset of at least 3.
RESOLUTION = (518, 294)  # Width, height
SEED = 42
WORKERS = 8
DMPE_DEVICE = "auto"  # Prefer CUDA and fall back to CPU. Set "cpu", "cuda", "mps", or "numpy" explicitly to override.
DMPE_BATCH_SIZE = 16  # Maximum frames per batch on a PyTorch backend.
GT_DEPTH_SCALE = 200.0  # LongRecon stores EXR depth normalized by this scale; multiply to get metres.

TRANSLATION_STD_M = 0.02  # Per relative step and axis, before scale reduction.
ROTATION_STD_DEG = 0.1  # Per relative step and rotation-vector axis.
DEPTH_LOG_STD = 0.02  # Per-frame depth scale noise in log space
BLUR_SIGMA_PX = 0.8
MONOCULAR_SCALE = 0.1

POINTS_PER_FRAME = 256
SPARSE_POINTS_PER_FRAME = 2048
RGB_OUTPUT = None  # Set to a Path to also export resized RGB.
TRAJECTORY_3D_PNG_PATH = Path(__file__).resolve().parents[1] / "trajectory_3d.png"  # None skips this view.
TRAJECTORY_2D_PNG_PATH = Path(__file__).resolve().parents[1] / "trajectory_2d.png"  # None skips this view.
SUMMARY_PATH = Path(__file__).resolve().parents[1] / "benchmark_results/eval_example_summary.json"


## Data preparation and simulated predictions


def load_sequence(sequence, frame_limit):
    """Return depth paths, camera-to-world poses and intrinsics for a LongRecon sequence."""
    depth_paths = {}
    for folder in (sequence / "depth_exr_unzipped", sequence / "depth_exr"):
        for path in folder.glob("depth_*.exr"):
            match = re.fullmatch(r"depth_(\d+)\.exr", path.name)
            if match:
                frame_id = int(match[1])
                if frame_id in depth_paths:
                    raise ValueError(f"Duplicate EXR frame {frame_id} in {folder}")
                depth_paths[frame_id] = path
        if depth_paths:
            break

    frame_ids = sorted(depth_paths)
    if len(frame_ids) < 3:
        raise ValueError(f"Expected at least three extracted depth_*.exr files in {sequence}/depth_exr_unzipped or depth_exr")
    if frame_limit is not None and frame_limit < len(frame_ids):
        indices = np.linspace(0, len(frame_ids) - 1, frame_limit, dtype=int)
        frame_ids = [frame_ids[i] for i in indices]

    def load_metadata(folder, shape):
        folder = sequence / "pose" / folder
        return np.stack([np.loadtxt(folder / f"{i:06d}.txt").reshape(shape) for i in frame_ids])

    return [depth_paths[i] for i in frame_ids], load_metadata("T_wc", (4, 4)), load_metadata("K", (3, 3))


def prediction_intrinsics(source_shape, size, gt_k):
    """Return GT intrinsics resized to the prediction image's (width, height) grid."""
    source_h, source_w = source_shape
    width, height = size
    sx, sy = width / source_w, height / source_h
    image_transform = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return image_transform @ gt_k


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
    """Integrate noisy relative camera motions starting from the reference first pose."""
    prediction = gt_pose.copy()
    translation_noise = rng.normal(0, TRANSLATION_STD_M, (len(gt_pose), 3))
    rotation_vectors = rng.normal(0, np.deg2rad(ROTATION_STD_DEG), (len(gt_pose), 3))
    rotation_noise = Rotation.from_rotvec(rotation_vectors).as_matrix()

    for i in range(1, len(gt_pose)):
        previous_gt_rotation = gt_pose[i - 1, :3, :3]
        relative_rotation = previous_gt_rotation.T @ gt_pose[i, :3, :3]
        relative_translation = previous_gt_rotation.T @ (gt_pose[i, :3, 3] - gt_pose[i - 1, :3, 3])

        # Express each noisy step in the previous predicted camera's frame.
        previous_prediction = prediction[i - 1]
        prediction[i, :3, :3] = previous_prediction[:3, :3] @ relative_rotation @ rotation_noise[i]
        prediction[i, :3, 3] = (
            previous_prediction[:3, 3]
            + previous_prediction[:3, :3] @ (relative_translation + translation_noise[i])
        )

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
    dmpe_device = DMPE_DEVICE
    if dmpe_device == "auto":
        import torch

        dmpe_device = "cuda" if torch.cuda.is_available() else "cpu"

    width, height = RESOLUTION
    sequence = Path(SEQUENCE)
    paths, gt_pose, native_k = load_sequence(sequence, FRAME_LIMIT)
    frame_ids = [int(path.stem.rsplit("_", 1)[1]) for path in paths]
    source_shape = read_depth(paths[0]).shape
    grid = pixel_grid(source_shape, (height, width), None, RESOLUTION, (0, 0), None, None)
    pred_k = prediction_intrinsics(source_shape, RESOLUTION, native_k)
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
            export_rgb(sequence, frame_ids[index], RGB_OUTPUT)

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

        sparse_pixels = frame_rng.choice(
            candidates, min(SPARSE_POINTS_PER_FRAME, len(candidates)), replace=False,
        )
        sparse_rows, sparse_cols = np.divmod(sparse_pixels, width)
        sparse_xyz = backproject(
            sparse_cols, sparse_rows, predicted[sparse_rows, sparse_cols], inverse_k[index], pred_pose[index],
        )
        sparse = SparsePointFrame(
            pixels_xy=np.column_stack((sparse_cols, sparse_rows)),
            points_world=sparse_xyz,
            image_size=RESOLUTION,
        )
        return gt_xyz, pred_xyz, sparse, gt_possible, pred_possible

    if RGB_OUTPUT is not None:
        RGB_OUTPUT.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {len(paths)} frames at {width}x{height}", file=sys.stderr)
    gt_clouds, pred_clouds, sparse_frames = [], [], []
    gt_possible_points = pred_possible_points = 0
    for count, (gt_xyz, pred_xyz, sparse, gt_possible, pred_possible) in enumerate(
        ordered_results(prepare, len(paths), WORKERS), 1
    ):
        gt_clouds.append(gt_xyz)
        pred_clouds.append(pred_xyz)
        sparse_frames.append(sparse)
        gt_possible_points += gt_possible
        pred_possible_points += pred_possible
        if count % 300 == 0 or count == len(paths):
            print(f"Prepared {count}/{len(paths)} frames", file=sys.stderr)

    ### ================================================
    ### ========= See Here for Example Usage ! =========
    ### ================================================

    ## === Pose evaluation (ATE, ARE, and RPE) ===
    # N is the number of matched frames. Align the GT and prediction arrays by frame index.
    # Example single T_wc pose: np.eye(4), with camera center at the world origin.
    pose_eval = PoseEval(
        gt_pose=gt_pose,      # (N, 4, 4) camera-to-world matrices; translations in metres.
        pred_pose=pred_pose,  # (N, 4, 4) camera-to-world matrices in prediction units.
    )
    pose = pose_eval.evaluate(
        png_3d_path=TRAJECTORY_3D_PNG_PATH,
        png_2d_path=TRAJECTORY_2D_PNG_PATH,
    )

    # Sim3 shares for all below (DMPE, SparseRecon DMPE, and NearestNeighborGeometry)
    sim3 = pose_eval.sim3_align  # (R: (3, 3), t: (3,), s: float), so X_gt = s * R @ X_pred + t.

    ##  === DMPE evaluation (RMSE, delta_1, and coverage) ===
    # Depth inputs can also be lists or (N, H, W) arrays on their own image grids.
    # Each loader returns one (H, W) optical-axis depth map for frame index i.
    # DMPE loads frames on demand and assembles batches internally.
    print('Dense DMPE Evaluation..')
    dmpe = DMPE(
        gt_depth=lambda i: read_depth(paths[i]),  # (720, 1280), in metres.
        gt_pose=gt_pose,  # (N, 4, 4), in the same frame order as the depth maps.
        pred_depth=lambda i: np.load(depth_dir / f"pred_{i:06d}.npy", allow_pickle=False),  # (294, 518).
        pred_pose=pred_pose,
        gt_intrinsics=native_k,  # (N, 3, 3) on the GT grid; a shared (3, 3) K also works.
        pred_intrinsics=pred_k,   # (N, 3, 3) on the prediction grid; depths use pred_pose units.
        Sim3_align=sim3,
        frame_ids=frame_ids,    # N unique IDs, e.g. [0, 5, 10] for three matched frames.
        resize=RESOLUTION,     # (width, height) of the resized GT grid, here (518, 294).
        device=dmpe_device,
        workers=WORKERS,
        batch_size=DMPE_BATCH_SIZE,
        show_progress=True,
    ).evaluate()

    ##  === Sparse Recon Method DMPE evaluation (RMSE, delta_1, and coverage) ===
    # List of N SparsePointFrame objects; a frame can have any number M of observations.
    # Example frame with two observations on the 518 x 294 prediction grid:
    # SparsePointFrame(
    #     pixels_xy=np.array([[120, 45], [202, 87]]),             # (M, 2), (column, row).
    #     points_world=np.array([[0.2, 0.1, 3.0], [0.9, 0.3, 4.0]]),  # (M, 3), (X, Y, Z).
    #     image_size=(518, 294),                                  # (width, height).
    # )
    # points_world uses the same world frame and units as pred_pose before Sim(3).
    # For an empty frame, pass arrays of shape (0, 2) and (0, 3).
    print('Sparse DMPE Evaluation..')
    sparse_dmpe = DMPE(
        gt_depth=lambda i: read_depth(paths[i]),
        gt_pose=gt_pose,
        pred_depth=sparse_frames,  # One SparsePointFrame per matched frame.
        pred_pose=pred_pose,
        gt_intrinsics=native_k,
        prediction="sparse",
        Sim3_align=sim3,
        frame_ids=frame_ids,
        resize=RESOLUTION,
        device=dmpe_device,
        workers=WORKERS,
        batch_size=DMPE_BATCH_SIZE,
        show_progress=True,
    ).evaluate()

    ## === Nearest-neighbor evaluation (Acc, Comp, and CD, both in RMSE and in MEAN) ===
    # Fused XYZ clouds are in their own world frames, before Sim(3) alignment.
    # GT and prediction can contain different numbers of points.
    # Short sequence only ! Dont use it for large pointcloud files.
    gt_points = np.concatenate(gt_clouds)
    pred_points = np.concatenate(pred_clouds)
    print(f"Scoring fused clouds with {len(gt_points):,} points each", file=sys.stderr)
    geometry = NearestNeighborGeometry(
        gt_points=gt_points,      # (M_gt, 3), XYZ in metres.
        gt_pose=gt_pose,
        pred_points=pred_points,  # (M_pred, 3), XYZ in prediction units.
        pred_pose=pred_pose,
        Sim3_align=sim3,
        workers=WORKERS,
    ).evaluate()

    ## Summary
    return {
        "sequence": str(sequence),
        "frames": len(paths),
        "resolution_wh": RESOLUTION,
        "seed": SEED,
        "simulation": {
            "predicted_world_scale": MONOCULAR_SCALE,
            "translation_step_std_m_per_axis_before_scaling": TRANSLATION_STD_M,
            "rotation_step_std_deg_per_axis": ROTATION_STD_DEG,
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
                "dmpe_rmse_m", "dmpe_delta_1", "pred_pixels", "reference_pixels",
            )},
            "coverage_%": dmpe["dmpe_coverage_pct"],
        },
        "sparse_dmpe": {
            "max_points_per_frame": SPARSE_POINTS_PER_FRAME,
            **{name: sparse_dmpe[name] for name in (
                "dmpe_rmse_m", "dmpe_delta_1", "pred_pixels", "reference_pixels",
            )},
            "coverage_%": sparse_dmpe["dmpe_coverage_pct"],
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


if __name__ == "__main__":
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    with TemporaryDirectory(prefix="longrecon-eval-example-") as depth_dir:
        results = evaluate(Path(depth_dir))

    report = json.dumps(results, indent=2, allow_nan=False)
    print(report)
    if SUMMARY_PATH is not None:
        SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY_PATH.write_text(report + "\n", encoding="utf-8")

'''
## Example Output (NumPy backend, original GT-camera depth cutoff)

Preparing 1763 frames at 518x294
Prepared 300/1763 frames
Prepared 600/1763 frames
Prepared 900/1763 frames
Prepared 1200/1763 frames
Prepared 1500/1763 frames
Prepared 1763/1763 frames
Dense DMPE Evaluation..
DMPE 0/1,763 frames | ETA pending
DMPE 152/1,763 frames (8.6%) | 75.9 frames/s | ETA 0:00:22
DMPE 340/1,763 frames (19.3%) | 84.7 frames/s | ETA 0:00:17
DMPE 505/1,763 frames (28.6%) | 83.9 frames/s | ETA 0:00:15
DMPE 669/1,763 frames (37.9%) | 83.3 frames/s | ETA 0:00:14
DMPE 832/1,763 frames (47.2%) | 82.9 frames/s | ETA 0:00:12
DMPE 994/1,763 frames (56.4%) | 82.4 frames/s | ETA 0:00:10
DMPE 1,161/1,763 frames (65.9%) | 81.9 frames/s | ETA 0:00:08
DMPE 1,313/1,763 frames (74.5%) | 81.0 frames/s | ETA 0:00:06
DMPE 1,468/1,763 frames (83.3%) | 80.6 frames/s | ETA 0:00:04
DMPE 1,675/1,763 frames (95.0%) | 82.9 frames/s | ETA 0:00:02
DMPE 1,763/1,763 frames (100.0%) | 83.6 frames/s | ETA 0:00:00
Sparse DMPE Evaluation..
DMPE 0/1,763 frames | ETA pending
DMPE 234/1,763 frames (13.3%) | 114.8 frames/s | ETA 0:00:14
DMPE 461/1,763 frames (26.1%) | 114.1 frames/s | ETA 0:00:12
DMPE 685/1,763 frames (38.9%) | 113.3 frames/s | ETA 0:00:10
DMPE 906/1,763 frames (51.4%) | 112.6 frames/s | ETA 0:00:08
DMPE 1,149/1,763 frames (65.2%) | 114.0 frames/s | ETA 0:00:06
DMPE 1,409/1,763 frames (79.9%) | 116.6 frames/s | ETA 0:00:04
DMPE 1,653/1,763 frames (93.8%) | 117.3 frames/s | ETA 0:00:01
DMPE 1,763/1,763 frames (100.0%) | 118.5 frames/s | ETA 0:00:00
Scoring fused clouds with 451,328 points each
{
  "sequence": "/Users/Documents/Dataset/Example/Seq-00-Example",
  "frames": 1763,
  "resolution_wh": [
    518,
    294
  ],
  "seed": 42,
  "simulation": {
    "predicted_world_scale": 0.1,
    "translation_step_std_m_per_axis_before_scaling": 0.02,
    "rotation_step_std_deg_per_axis": 0.1,
    "depth_log_scale_std_per_frame": 0.02,
    "depth_gaussian_sigma_px": 0.8,
    "max_gt_depth_m": 200.0
  },
  "sim3_prediction_to_gt": {
    "scale": 10.137196370406732,
    "rotation": [
      [
        0.9999770085735877,
        0.006237569104228508,
        0.0026598977214216993
      ],
      [
        -0.005847790008582644,
        0.9918301833938259,
        -0.12743112124196776
      ],
      [
        -0.0034330272696225243,
        0.12741263689540192,
        0.9918438557974367
      ]
    ],
    "translation_m": [
      -1.1364538732228908,
      -0.5621321717317609,
      -2.339399446750729
    ]
  },
  "pose": {
    "ate_rmse_m": 2.058929630320131,
    "are_rmse_deg": 4.861334303011466,
    "rpe_translation_rmse_m": 0.035353362876484884,
    "rpe_rotation_rmse_deg": 0.17489392949262014
  },
  "dmpe": {
    "dmpe_rmse_m": 2.8284876075969105,
    "dmpe_delta_1": 0.8486692847536044,
    "pred_pixels": 203506611,
    "reference_pixels": 203506611,
    "coverage_%": 100.0
  },
  "sparse_dmpe": {
    "max_points_per_frame": 2048,
    "dmpe_rmse_m": 3.0046317263621125,
    "dmpe_delta_1": 0.8484317392229155,
    "pred_pixels": 3610624,
    "reference_pixels": 203506611,
    "coverage_%": 1.774204770183117
  },
  "nearest_neighbor": {
    "max_points_per_frame": 256,
    "points_per_cloud": 451328,
    "gt_points_before_sampling": 203506611,
    "pred_points_before_sampling": 203506611,
    "GT_coverage_%": 0.22177559627288962,
    "Pred_coverage_%": 0.22177559627288962,
    "acc_mean_m": 0.8089510433318575,
    "comp_mean_m": 0.23414994829170807,
    "cd_mean_m": 0.5215504958117828,
    "acc_rmse_m": 1.0854754779286142,
    "comp_rmse_m": 0.2901928245076888,
    "cd_rmse_m": 0.6878341512181515
  }
}

'''
