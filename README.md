<h1 align="center">Are We Ready for Long-Sequence 3D Reconstruction? The LongRecon Benchmark Suite</h1>

<h4 align="center"><a href="https://huggingface.co/datasets/DengKaiCQ/LongRecon" target="_blank">Huggingface</a></h4>

A large-scale benchmark for continuous, long-sequence 3D reconstruction. Each sequence uses Unreal Engine to render synchronized RGB and depth along a camera trajectory, and get the ground-truth camera intrinsics and poses directly from the engine.

<div align="center">
<img src="./assets/longrecon-overview.jpg" width="100%" height="auto">
</div>

## Introduction

LongRecon is a benchmark for continuous, long-sequence 3D reconstruction rendered in Unreal Engine 5.8. It uses Lumen's ray-traced lighting and reflections to produce high-fidelity RGB images close to the photo in real life, while the engine provides synchronized, dense metric depth and ground-truth 6-DoF camera poses in a shared world coordinate system. In total, LongRecon contains 336,361 frames across 8 sequences, with a total camera trajectory length of 64.952 km and a total duration of 186 minutes.

Common evaluation benchmark of Oxford Spires, KITTI Odometry, and VBR have average trajectory lengths of approximately 0.32 km, 2.02 km, and 2.31 km, respectively. These benchmarks often use handheld or vehicle-mounted rigs, which tend to keep motion near ground level. Forward-facing cameras also tend to look along the direction of travel. And in their outdoor captures, depth measurements are often sparse while reference poses are typically estimated through bundle adjustment or derived from sensors with noise such as GNSS and IMUs.

We designed LongRecon Benchmark with average 8.119 km with the longest sequence, Seq-05-Hillside, covering 18.569 km. This benchmark is to evaluate reconstruction over longer trajectories with more varied camera motion. In Unreal Engine, human operators pilot a collision-enabled camera with drone-like dynamics and movement using an Xbox controller. The resulting trajectories average about 8.119 km and include substantial climbs and descents, with camera orientations that can vary independently of the direction of travel (See the figure below).

LongRecon Benchmark aims to fill this gap by enabling researchers to evaluate whether 3D geometry models like VGGTs, SfMs or SLAMs remain geometrically accurate and consistent over kilometer-scale trajectories with substantial changes in altitude and viewing direction. This benchmark provides RGB-D long sequence data, which can also be applied to algorithms such as RGB-D SLAM, Mono Depth Estimation or Video Depth Estimation for their evaluation.

Nearly fifteen years ago, the KITTI benchmark asked the computer vision community: _Are we ready for autonomous driving?_ As 2026 draws to a close, we pose a similar question: **_Are we ready for 3D reconstruction from long sequences?_**

<div align="center">
<img src="./assets/traj_view_direction.png" width="100%" height="auto">
<img src="./assets/pointcloud-detail.png" width="100%" height="auto">
</div>

## 📊 1. Benchmark specifications

| Property | Value |
| --- | --- |
| RGB and depth resolution | 720p (1280 × 720 pixels) |
| Frame rate | 30 FPS |
| Typical sequence duration | 17–32 minutes |
| Average frames count | 42,041 frames / seq |
| Average camera path length | 8.090 km / seq |

The benchmark targets the time duration of a single-battery flight for a compact DJI drone.

## 📥 2. Getting the data

### Download from the command line

Install the Hugging Face CLI.

```bash
python -m pip install -U huggingface_hub
```

**Download the full dataset**.

```bash
hf download DengKaiCQ/LongRecon --repo-type dataset --local-dir ./LongRecon
```

**If you'd like download only RGB and camera poses**. Below selects the files under each sequence's `image_jpg/` directory and its `pose.zip`.

```bash
hf download DengKaiCQ/LongRecon --repo-type dataset --include "*/image_jpg/*" --include "*/pose.zip" --local-dir ./LongRecon-RGB-Pose
```

You can also manually download individual archives from the [LongRecon HF Link](https://huggingface.co/datasets/DengKaiCQ/LongRecon/tree/main/LongRecon-Benchmark).

### Download via HF-Mirror from mainland China

If transfers from Hugging Face are slow, set the mirror endpoint in your terminal and run either download command above in the same terminal.

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
```

### Extract the archives

Use the parallel extractor to unpack RGB or depth archives quickly. It processes up to **8 ZIP shards in parallel** by default. 

```bash
python -u utils/extract_image_or_depth_zips.py
```

The script writes the extracted files into a sibling directory alongside the input folder.

Extract `pose.zip` at the sequence root to create `pose/`.

## 🗂️ 3. Data layout
Each sequence is distributed as ZIP archives together with preview videos and PLY visualizations.

```text
LongRecon-Benchmark/
└── <Sequence Name>/
    ├── depth_exr/
    │   ├── depth_exr_0001.zip
    │   └── ...
    ├── image_jpg/
    │   ├── image_jpg_0001.zip
    │   └── ...
    ├── pose.zip
    ├── image_video.mp4
    ├── depth_video.mp4
    ├── camera_viz_5_steps.ply
    ├── global_pcd_4000x_downsampled.ply
    └── length.txt
```

Extract the depth and RGB archives into `depth_exr/` and `image_jpg/`, respectively. Extract `pose.zip` into the sequence directory to create `pose/`.

```text
<Sequence Name>/
├── image_jpg_unzipped/
│   └── image_000000.jpeg, ...
├── depth_exr_unzipped/
│   └── depth_000000.exr, ...
└── pose/
    ├── K/
    │   └── 000000.txt, ...
    ├── T_wc/
    │   └── 000000.txt, ...
    └── T_cw/
        └── 000000.txt, ...
```

Sequences can also include `image_video.mp4` and `depth_video.mp4` for previewing the trajectory, `camera_viz_5_steps.ply` for viewing camera poses, `global_pcd_4000x_downsampled.ply` for viewing the scene, and `length.txt` for the total camera path length.

## 🧭 4. Coordinate conventions

Each frame provides a 3×3 intrinsics matrix `K` and two 4×4 homogeneous pose matrices. For homogeneous column vectors, the transforms are defined as follows.

- **Camera pose** follows OpenCV conventions. `+X` points right, `+Y` points down, and `+Z` points forward along the optical axis, in meters.

 - **The EXR depth** used for fusion is camera-space `Z` depth. Multiply the stored depth values by `200` to obtain meters (`depth_meter = depth * 200`).

## 🛠️ 5. Python Tools Installation

Run the commands below from the repository root.

```bash
conda create -n longrecon python=3.11 -y
conda activate longrecon
python -m pip install -r requirements.txt
```

## 💻 6. Python Tools Usage

### Inspect an EXR depth map

Pass the path to an extracted EXR to print the selected depth channel, image dimensions, and raw sample statistics.

```bash
python utils/readexr.py "path/to/sequence/depth_exr/depth_000000.exr"
```

### Fuse RGB-D frames into a point cloud

Set `DATA_DIR` in [utils/fuse_pcd.py](utils/fuse_pcd.py) to the extracted sequence directory and run the command below.

```bash
python -u utils/fuse_pcd.py
```

The script uses frame IDs shared by RGB, EXR, `K`, and `T_wc`. By default it uses `FRAME_STEP = 5` frames and samples `SAMPLE_RATIO = 0.00125` of the valid pixels per selected frame, producing `global_pcd_4000x_downsampled.ply` in the sequence directory. Set `STORAGE_MODE = "disk"` to write and merge temporary PLY chunks for sequences that need more memory than is available.

For a dense preview of the first few matching frames, set `FRAME_STEP = 1`, `SAMPLE_RATIO = 1.0`, and a small `MAX_FRAMES`. To fuse specific frame IDs with [utils/fuse_selected_frames.py](utils/fuse_selected_frames.py), set `FRAME_IDS` and adapt its directory and filename templates to the extracted layout.

### Export camera frustums and path length

Set `DATA_DIR` in [utils/export_camera_frustums.py](utils/export_camera_frustums.py) to the extracted sequence directory. On case-sensitive file systems, set `POSE_DIR = DATA_DIR / "pose"` to match the archive.

```bash
python utils/export_camera_frustums.py
```

The script exports colored wireframe frustums to `camera_viz_5_steps.ply` by default. Set `is_glb = True` to also export GLB. The `length.txt` file records the total path length in meters using all `T_wc` poses, even when the visualization uses a frame step.

### Evaluate a camera trajectory

The [VGGT-Long trajectory evaluation script](eval/ate_single_vggt_long.py) takes estimated and ground-truth trajectories in KITTI format and reports ATE and RPE. Set `pose_est_path` and `pose_gt_path` in the script before running it. Evaluation also requires `evo==1.14.0`, `scipy`, and `matplotlib`.

## 🔬 7. Evaluation

Before running the evalutaion, install the requirement of `evo`
```bash
pip install evo==1.14.0
```

[example_usage.py](eval/example_usage.py) demonstrates pose and geometry evaluation on a LongRecon sequence using simulated predictions with **Example scenario**.

Set `SEQUENCE` to the absolute path of an extracted sequence containing `depth_exr/`, `pose/T_wc/`, and `pose/K/`. Set `FRAME_LIMIT = 8` for a quick run, or `None` to evaluate all frames. Run from the repository root

```bash
python eval/example_usage.py
```

| Evaluator | Inputs | Metrics |
| --- | --- | --- |
| `PoseEval` | Frame-matched camera-to-world poses (`T_wc`) | ATE, ARE, and translational and rotational RPE |
| `DMPE` | Matched poses, camera intrinsics, and depth maps, dense pointmaps, or sparse 3D points with pixel coordinates | RMSE, δ₁, and coverage (%) |
| `NearestNeighborGeometry` | Predicted and reference fused XYZ point clouds and matched poses | Mean and RMSE variants of Accuracy, Completeness, and Chamfer Distance |

To evaluate your own predictions, follow the calls in `example_usage.py`. The example fits one prediction-to-GT Sim(3) with `PoseEval` and passes it to both geometry evaluators.

The script writes metrics to `benchmark_results/eval_example_summary.json` and saves `trajectory_2d.png` and `trajectory_3d.png` in the repository root.


## 🎬 8. Example scenario

`/Example/Seq-00-Example/` contains **1,763 frames** at 30 FPS (about **58 seconds**) along a **396.101 m** camera path. Extract the archives using the same layout as the benchmark sequences. [Example on Hugging Face](https://huggingface.co/datasets/DengKaiCQ/LongRecon/tree/main/Example)


You can open the PLY point cloud and camera frustums in [MeshLab](https://www.meshlab.net/).

<div align="center">
<img src="./assets/example-pointcloud.jpg" width="60%" height="auto">
</div>

And the actual rendered example scene would be like

<div align="center">
<img src="./assets/example-ue.jpg" width="60%" height="auto">
</div>

## Terms of use

The code in this repository is available under the [BSD 3-Clause License](LICENSE). By downloading LongRecon Benchmark, you agree to use it solely for non-commercial purposes, such as research and benchmark evaluation. Use of the dataset, in whole or in part, to train, pre-train, or fine-tune a deep learning model is prohibited. [Dataset terms on Hugging Face](https://huggingface.co/datasets/DengKaiCQ/LongRecon#terms-of-use)

## Citation

If you use this repository in your academic project, please cite our work below:

```
Oops, working on it :)
```
