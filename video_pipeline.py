"""
Full real-world video to nerf2mesh to hybrid showcase pipeline.

This version is more robust for iterative capstone work:
- resumes nerf2mesh from existing checkpoints instead of restarting
- writes fuller camera intrinsics into transforms json
- exports training curves from checkpoints
- publishes website-ready artifacts for nerf_website2
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh


def get_args():
    p = argparse.ArgumentParser("Video to 3D mesh pipeline")
    p.add_argument("--video", required=True, help="Path to input video (.mp4 .mov .avi)")
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--n_frames", type=int, default=80, help="Number of frames to extract")
    p.add_argument("--colmap_path", default="colmap", help="Path to COLMAP binary")
    p.add_argument("--nerf2mesh", default=r"D:\Projects\nerf2mesh", help="Path to nerf2mesh directory")
    p.add_argument("--website_dir", default=r"D:\Projects\nerf_website2", help="Path to website directory")
    p.add_argument("--workspace", default=None, help="nerf2mesh workspace override")
    p.add_argument("--skip_training", action="store_true", help="Skip nerf2mesh training")
    p.add_argument("--skip_colmap", action="store_true", help="Skip COLMAP")
    p.add_argument("--publish_website", action="store_true", help="Publish results into nerf_website2")
    p.add_argument("--resume", action="store_true", help="Resume from latest checkpoint when available")
    p.add_argument("--force_scratch", action="store_true", help="Ignore existing checkpoints")
    p.add_argument("--stage0_iters", type=int, default=20000, help="Stage-0 nerf2mesh iters")
    p.add_argument("--stage0_downscale", type=int, default=4, help="Stage-0 training downscale")
    p.add_argument("--stage0_num_rays", type=int, default=1024, help="Stage-0 num_rays")
    p.add_argument("--stage0_lr", type=float, default=5e-4, help="Stage-0 learning rate")
    p.add_argument("--bound", type=float, default=2.0, help="Training bound")
    p.add_argument("--scale", type=float, default=0.25, help="Camera scale factor")
    p.add_argument("--mesh_mcubes_reso", type=int, default=512, help="Marching cubes resolution for exported mesh")
    p.add_argument("--mesh_decimate_target", type=int, default=300000, help="Triangle target for exported mesh")
    p.add_argument("--mesh_env_reso", type=int, default=256, help="Outer environment mesh resolution")
    p.add_argument("--mesh_clean_min_f", type=int, default=8, help="Minimum face count for connected-component cleanup")
    p.add_argument("--mesh_clean_min_d", type=int, default=5, help="Minimum component diameter percentage for cleanup")
    p.add_argument("--mesh_visibility_culling", action="store_true", help="Cull mesh faces using train-view visibility")
    p.add_argument("--mesh_visibility_dilation", type=int, default=5, help="Visibility dilation for mesh culling")
    p.add_argument("--mesh_keep_largest_component", action="store_true", help="Keep only the largest connected inner mesh component")
    p.add_argument("--mesh_crop_from_colmap", action="store_true", help="Crop exported mesh to COLMAP sparse-point bounds")
    p.add_argument("--mesh_crop_margin", type=float, default=0.15, help="Relative bbox margin for COLMAP-based mesh crop")
    p.add_argument("--force_mesh_export", action="store_true", help="Force mesh export even if mesh_0.ply already exists")
    p.add_argument("--mesh_only", action="store_true", help="Only export/publish artifacts from existing checkpoints")
    return p.parse_args()


def extract_frames(video_path, frames_dir, n_frames):
    print(f"\n[Step 1] Extracting/copying frames ...")
    os.makedirs(frames_dir, exist_ok=True)

    # If video_path is a folder of images, just copy them
    if os.path.isdir(video_path):
        exts = {'.jpg','.jpeg','.png','.JPG','.JPEG','.PNG'}
        imgs = sorted([f for f in os.listdir(video_path)
                       if os.path.splitext(f)[1] in exts])
        # Sample evenly if too many
        if len(imgs) > n_frames:
            step = len(imgs) // n_frames
            imgs = imgs[::step][:n_frames]
        for fname in imgs:
            src = os.path.join(video_path, fname)
            dst = os.path.join(frames_dir, fname)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
        print(f"  Copied {len(imgs)} images -> {frames_dir}")
        return len(imgs)

    # Otherwise treat as video file
    try:
        import cv2
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "opencv-python", "-q"], check=True)
        import cv2

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    print(f"  Video: {total} frames  {fps:.1f} fps")
    step = max(1, total // n_frames)
    saved = 0; frame_id = 0
    while cap.isOpened() and saved < n_frames:
        ret, frame = cap.read()
        if not ret: break
        if frame_id % step == 0:
            cv2.imwrite(os.path.join(frames_dir, f"frame_{saved:04d}.jpg"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
        frame_id += 1
    cap.release()
    print(f"  Extracted {saved} frames -> {frames_dir}")
    return saved


def run_colmap(frames_dir, colmap_dir, colmap_bin):
    print(f"\n[Step 2] Running COLMAP sparse reconstruction ...")
    print(f"  Input images : {frames_dir}")
    print(f"  Output dir   : {colmap_dir}")

    os.makedirs(colmap_dir, exist_ok=True)

    cmd = [
        colmap_bin,
        "automatic_reconstructor",
        "--workspace_path",
        colmap_dir,
        "--image_path",
        frames_dir,
        "--quality",
        "medium",
        "--single_camera",
        "1",
    ]

    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"  ERROR: COLMAP failed with exit code {result.returncode}")
        sys.exit(1)

    sparse_dir = os.path.join(colmap_dir, "sparse", "0")
    if not os.path.exists(sparse_dir):
        sparse_dir = os.path.join(colmap_dir, "sparse")

    print(f"  COLMAP done -> {sparse_dir}")
    return sparse_dir


def read_colmap_cameras_text(path):
    cameras = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cam_id = int(parts[0])
            cameras[cam_id] = {
                "model": parts[1],
                "width": int(parts[2]),
                "height": int(parts[3]),
                "params": list(map(float, parts[4:])),
            }
    return cameras


def read_colmap_images_text(path):
    images = {}
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if not line.startswith("#")]
    i = 0
    while i < len(lines):
        parts = lines[i].strip().split()
        if len(parts) >= 10:
            img_id = int(parts[0])
            qw, qx, qy, qz = map(float, parts[1:5])
            tx, ty, tz = map(float, parts[5:8])
            images[img_id] = {
                "q": [qw, qx, qy, qz],
                "t": [tx, ty, tz],
                "cam_id": int(parts[8]),
                "name": parts[9],
            }
        i += 2
    return images


def read_colmap_points3d_text(path):
    points = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            points.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not points:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def quat_to_rotation(q):
    qw, qx, qy, qz = q
    return np.array(
        [
            [1 - 2 * qy ** 2 - 2 * qz ** 2, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
            [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx ** 2 - 2 * qz ** 2, 2 * qy * qz - 2 * qx * qw],
            [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx ** 2 - 2 * qy ** 2],
        ]
    )


def colmap_to_transforms(sparse_dir, output_json, colmap_bin="colmap"):
    print("\n[Step 3] Converting COLMAP output -> transforms.json ...")

    cam_txt = os.path.join(sparse_dir, "cameras.txt")
    img_txt = os.path.join(sparse_dir, "images.txt")

    if not os.path.exists(cam_txt):
        subprocess.run(
            [
                colmap_bin,
                "model_converter",
                "--input_path",
                sparse_dir,
                "--output_path",
                sparse_dir,
                "--output_type",
                "TXT",
            ],
            check=False,
        )

    cameras = read_colmap_cameras_text(cam_txt)
    images = read_colmap_images_text(img_txt)
    cam = list(cameras.values())[0]
    width = cam["width"]
    height = cam["height"]
    params = cam["params"]
    model = cam["model"]

    if model in ["SIMPLE_RADIAL", "SIMPLE_PINHOLE", "RADIAL"]:
        fl_x = fl_y = params[0]
        cx = params[1] if len(params) > 1 else width / 2.0
        cy = params[2] if len(params) > 2 else height / 2.0
    elif model in ["PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"]:
        fl_x = params[0]
        fl_y = params[1]
        cx = params[2]
        cy = params[3]
    else:
        fl_x = fl_y = params[0]
        cx = width / 2.0
        cy = height / 2.0

    camera_angle_x = 2 * np.arctan(width / (2 * fl_x))
    camera_angle_y = 2 * np.arctan(height / (2 * fl_y))

    frames = []
    for _, img in images.items():
        rot = quat_to_rotation(img["q"])
        trans = np.array(img["t"])
        rt = np.eye(4)
        rt[:3, :3] = rot
        rt[:3, 3] = trans
        c2w = np.linalg.inv(rt)
        c2w[0:3, 1:3] *= -1
        frames.append(
            {
                "file_path": f"./train/{img['name']}",
                "transform_matrix": c2w.tolist(),
            }
        )

    frames.sort(key=lambda x: x["file_path"])
    transforms = {
        "w": int(width),
        "h": int(height),
        "fl_x": float(fl_x),
        "fl_y": float(fl_y),
        "cx": float(cx),
        "cy": float(cy),
        "camera_angle_x": float(camera_angle_x),
        "camera_angle_y": float(camera_angle_y),
        "frames": frames,
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(transforms, f, indent=2)

    print(f"  transforms.json -> {output_json}")
    print(f"  Frames written  -> {len(frames)}")
    return transforms, width, height


def prepare_nerf_dataset(frames_dir, transforms, scene_dir):
    print("\n[Step 4] Preparing nerf2mesh dataset structure ...")
    train_dir = os.path.join(scene_dir, "train")
    os.makedirs(train_dir, exist_ok=True)

    frame_files = sorted(
        [name for name in os.listdir(frames_dir) if name.lower().endswith((".jpg", ".jpeg", ".png"))]
    )
    for fname in frame_files:
        src = os.path.join(frames_dir, fname)
        dst = os.path.join(train_dir, fname)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)

    for split in ["train", "test", "val"]:
        with open(os.path.join(scene_dir, f"transforms_{split}.json"), "w", encoding="utf-8") as f:
            json.dump(transforms, f, indent=2)

    print(f"  Dataset ready -> {scene_dir}")
    return scene_dir


def crop_mesh_with_colmap(mesh_path, sparse_dir, margin_ratio=0.15):
    points_path = os.path.join(sparse_dir, "points3D.txt")
    if not os.path.exists(points_path):
        return None

    points = read_colmap_points3d_text(points_path)
    if points.shape[0] == 0:
        return None

    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    diag = bbox_max - bbox_min
    margin = np.maximum(diag * margin_ratio, 1e-3)
    lower = bbox_min - margin
    upper = bbox_max + margin

    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)

    inside = np.all((verts >= lower) & (verts <= upper), axis=1)
    face_keep = inside[faces].all(axis=1)
    if not np.any(face_keep):
        return None

    cropped = trimesh.Trimesh(vertices=verts, faces=faces[face_keep], process=False)
    cropped.remove_unreferenced_vertices()
    cropped.export(mesh_path)

    return {
        "mesh_path": mesh_path,
        "bbox_min": lower.tolist(),
        "bbox_max": upper.tolist(),
        "verts": int(len(cropped.vertices)),
        "faces": int(len(cropped.faces)),
    }


def find_latest_checkpoint(workspace, stage):
    ckpt_dir = os.path.join(workspace, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return None
    names = [
        os.path.join(ckpt_dir, name)
        for name in os.listdir(ckpt_dir)
        if name.endswith(".pth") and f"_stage{stage}_" in name
    ]
    if not names:
        return None
    names.sort(key=os.path.getmtime)
    return names[-1]


def export_training_curves(workspace, stage, output_dir):
    ckpt_path = find_latest_checkpoint(workspace, stage)
    if ckpt_path is None:
        return None

    state = torch.load(ckpt_path, map_location="cpu")
    stats = state.get("stats", {})
    train_loss = stats.get("loss", []) or []
    valid_loss = stats.get("valid_loss", []) or []
    results = stats.get("results", []) or []

    os.makedirs(output_dir, exist_ok=True)
    curve_png = os.path.join(output_dir, f"stage{stage}_curve.png")
    curve_json = os.path.join(output_dir, f"stage{stage}_curve.json")

    plt.figure(figsize=(8, 4.5))
    if train_loss:
        plt.plot(np.arange(1, len(train_loss) + 1), train_loss, label="train_loss", linewidth=2)
    if valid_loss:
        plt.plot(np.arange(1, len(valid_loss) + 1), valid_loss, label="valid_loss", linewidth=2)
    if results:
        plt.plot(np.arange(1, len(results) + 1), results, label="result", linewidth=2, linestyle="--")
    plt.title(f"nerf2mesh stage {stage} training")
    plt.xlabel("checkpointed epoch")
    plt.ylabel("value")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(curve_png, dpi=160)
    plt.close()

    payload = {
        "checkpoint": ckpt_path,
        "epoch": int(state.get("epoch", 0)),
        "global_step": int(state.get("global_step", 0)),
        "train_loss": train_loss,
        "valid_loss": valid_loss,
        "results": results,
    }
    with open(curve_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return {"png": curve_png, "json": curve_json, "stats": payload}


def collect_scene_outputs(scene_output_dir, workspace, scene_dir):
    os.makedirs(scene_output_dir, exist_ok=True)

    results_dir = os.path.join(workspace, "results")
    scene_manifest = {
        "workspace": workspace,
        "dataset": scene_dir,
        "artifacts": {},
    }

    for suffix, key in [("_rgb.mp4", "rgb_video"), ("_depth.mp4", "depth_video")]:
        if not os.path.isdir(results_dir):
            continue
        candidates = [
            os.path.join(results_dir, name)
            for name in os.listdir(results_dir)
            if name.endswith(suffix)
        ]
        if not candidates:
            continue
        candidates.sort(key=os.path.getmtime)
        src = candidates[-1]
        dst = os.path.join(scene_output_dir, os.path.basename(src))
        shutil.copy2(src, dst)
        scene_manifest["artifacts"][key] = dst

    for split in ["train", "val", "test"]:
        transforms_path = os.path.join(scene_dir, f"transforms_{split}.json")
        if os.path.exists(transforms_path):
            dst = os.path.join(scene_output_dir, os.path.basename(transforms_path))
            shutil.copy2(transforms_path, dst)
            scene_manifest["artifacts"][f"transforms_{split}"] = dst

    manifest_path = os.path.join(scene_output_dir, "scene_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(scene_manifest, f, indent=2)

    return scene_manifest


def _load_website_helpers(website_dir):
    app_path = os.path.join(website_dir, "app.py")
    spec = importlib.util.spec_from_file_location("nerf_website2_app", app_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compute_mesh_distance_metrics(orig_mesh, hybr_mesh):
    from scipy.spatial import cKDTree
    import trimesh

    pa, _ = trimesh.sample.sample_surface(orig_mesh, 20000)
    pb, _ = trimesh.sample.sample_surface(hybr_mesh, 20000)
    da, _ = cKDTree(pb).query(pa, k=1)
    db, _ = cKDTree(pa).query(pb, k=1)
    chamfer = float((np.mean(da) + np.mean(db)) / 2)
    hausdorff = float(max(np.max(da), np.max(db)))
    diag = float(np.linalg.norm(orig_mesh.bounds[1] - orig_mesh.bounds[0]))
    return {
        "chamfer": chamfer,
        "hausdorff": hausdorff,
        "chamfer_pct": (chamfer / diag * 100.0) if diag > 0 else 0.0,
    }


def publish_showcase_assets(scene_name, scene_dir, workspace, mesh_path, hybrid_path, website_dir):
    import trimesh

    static_dir = os.path.join(os.path.abspath(website_dir), "static", "showcase", scene_name)
    os.makedirs(static_dir, exist_ok=True)

    curve_dir = os.path.join(scene_dir, "training_curves")
    stage0_curve = export_training_curves(workspace, 0, curve_dir)
    stage1_curve = export_training_curves(workspace, 1, curve_dir)

    website = _load_website_helpers(website_dir)
    manifest = {
        "scene": scene_name,
        "dataset_dir": scene_dir,
        "workspace": workspace,
        "curves": {},
        "artifacts": {},
    }

    for stage_name, curve in [("stage0", stage0_curve), ("stage1", stage1_curve)]:
        if curve is None:
            continue
        png_name = f"{stage_name}_curve.png"
        json_name = f"{stage_name}_curve.json"
        shutil.copy2(curve["png"], os.path.join(static_dir, png_name))
        shutil.copy2(curve["json"], os.path.join(static_dir, json_name))
        manifest["curves"][stage_name] = {
            "png": f"/static/showcase/{scene_name}/{png_name}",
            "json": f"/static/showcase/{scene_name}/{json_name}",
            "epoch": curve["stats"]["epoch"],
            "global_step": curve["stats"]["global_step"],
        }

    if os.path.exists(mesh_path):
        mesh_name = "nerf2mesh_mesh.ply"
        shutil.copy2(mesh_path, os.path.join(static_dir, mesh_name))
        website.render_turntable(mesh_path, os.path.join(static_dir, "nerf2mesh_turntable.gif"), 36, 480)
        website.render_views(mesh_path, static_dir, 8, 360)
        mesh_obj = trimesh.load(mesh_path, force="mesh")
        manifest["artifacts"]["nerf2mesh"] = {
            "mesh": f"/static/showcase/{scene_name}/{mesh_name}",
            "gif": f"/static/showcase/{scene_name}/nerf2mesh_turntable.gif",
            "views": [f"/static/showcase/{scene_name}/view_{i:02d}.png" for i in range(8)],
            "stats": website.analyse_mesh(mesh_obj),
        }

    if os.path.exists(hybrid_path):
        hybrid_name = "hybrid_mesh.ply"
        shutil.copy2(hybrid_path, os.path.join(static_dir, hybrid_name))
        website.render_turntable(hybrid_path, os.path.join(static_dir, "hybrid_turntable.gif"), 36, 480)
        hybrid_obj = trimesh.load(hybrid_path, force="mesh")
        manifest["artifacts"]["hybrid"] = {
            "mesh": f"/static/showcase/{scene_name}/{hybrid_name}",
            "gif": f"/static/showcase/{scene_name}/hybrid_turntable.gif",
            "stats": website.analyse_mesh(hybrid_obj),
        }
        if "nerf2mesh" in manifest["artifacts"]:
            mesh_obj = trimesh.load(mesh_path, force="mesh")
            manifest["comparison"] = _compute_mesh_distance_metrics(mesh_obj, hybrid_obj)

    manifest_path = os.path.join(static_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def run_nerf2mesh(args, scene_dir, output_name):
    print("\n[Step 5] Running nerf2mesh training ...")
    workspace = args.workspace or os.path.join(args.nerf2mesh, "output", output_name)
    train_script = os.path.join(args.nerf2mesh, "main.py")

    stage0_ckpt = "scratch" if args.force_scratch else ("latest" if (args.resume or find_latest_checkpoint(workspace, 0)) else "scratch")
    env = os.environ.copy()
    env['TORCH_EXTENSIONS_DIR'] = os.path.join(workspace, 'torch_extensions')

    if not args.mesh_only:
        cmd = [
            sys.executable,
            train_script,
            scene_dir,
            "--workspace",
            workspace,
            "--stage",
            "0",
            "--iters",
            str(args.stage0_iters),
            "--lambda_entropy",
            "0",
            "--downscale",
            str(args.stage0_downscale),
            "--bound",
            str(args.bound),
            "--scale",
            str(args.scale),
            "--lr",
            str(args.stage0_lr),
            "--num_rays",
            str(args.stage0_num_rays),
            "--mcubes_reso",
            str(args.mesh_mcubes_reso),
            "--decimate_target",
            str(args.mesh_decimate_target),
            "--env_reso",
            str(args.mesh_env_reso),
            "--clean_min_f",
            str(args.mesh_clean_min_f),
            "--clean_min_d",
            str(args.mesh_clean_min_d),
            "--visibility_mask_dilation",
            str(args.mesh_visibility_dilation),
            "--ckpt",
            stage0_ckpt,
        ]
        if args.mesh_visibility_culling:
            cmd.append("--mesh_visibility_culling")
        if args.mesh_keep_largest_component:
            cmd.append("--keep_largest_component")
        print(f"  Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, cwd=args.nerf2mesh, env=env)
        if result.returncode != 0:
            print("  ERROR: nerf2mesh training failed")
            sys.exit(1)

    mesh_path = os.path.join(workspace, "mesh_stage0", "mesh_0.ply")
    if args.force_mesh_export or not os.path.exists(mesh_path):
        export_cmd = [
            sys.executable,
            train_script,
            scene_dir,
            "--workspace", workspace,
            "--stage", "0",
            "--test",
            "--test_no_video",
            "--ckpt", "latest",
            "--bound", str(args.bound),
            "--scale", str(args.scale),
            "--mcubes_reso", str(args.mesh_mcubes_reso),
            "--decimate_target", str(args.mesh_decimate_target),
            "--env_reso", str(args.mesh_env_reso),
            "--clean_min_f", str(args.mesh_clean_min_f),
            "--clean_min_d", str(args.mesh_clean_min_d),
            "--visibility_mask_dilation", str(args.mesh_visibility_dilation),
        ]
        if args.mesh_visibility_culling:
            export_cmd.append("--mesh_visibility_culling")
        if args.mesh_keep_largest_component:
            export_cmd.append("--keep_largest_component")
        print(f"  Exporting stage-0 mesh: {' '.join(export_cmd)}")
        result = subprocess.run(export_cmd, cwd=args.nerf2mesh, env=env)
        if result.returncode != 0:
            print("  ERROR: nerf2mesh mesh export failed")
            sys.exit(1)

    if not os.path.exists(mesh_path):
        print("  ERROR: mesh_stage0/mesh_0.ply was not produced")
        sys.exit(1)

    print(f"  Mesh saved -> {mesh_path}")
    return mesh_path, workspace


def ensure_stage0_mesh(args, scene_dir, output_name):
    workspace = args.workspace or os.path.join(args.nerf2mesh, 'output', output_name)
    mesh_path = os.path.join(workspace, 'mesh_stage0', 'mesh_0.ply')
    if os.path.exists(mesh_path) and not args.force_mesh_export:
        return mesh_path, workspace
    if find_latest_checkpoint(workspace, 0) is None:
        print('  ERROR: no stage-0 mesh and no stage-0 checkpoint were found')
        sys.exit(1)
    if args.force_mesh_export:
        print('  Forcing mesh export from the latest stage-0 checkpoint ...')
    else:
        print('  Existing mesh not found, exporting it from the latest stage-0 checkpoint ...')
    export_args = argparse.Namespace(**vars(args))
    export_args.mesh_only = True
    export_args.resume = True
    return run_nerf2mesh(export_args, scene_dir, output_name)


def run_hybrid(mesh_path, output_dir):
    print("\n[Step 6] Running hybrid mesh improvement ...")
    hybrid_script = r"D:\Projects\hybrid_v2.py"
    hybrid_out = os.path.join(output_dir, "hybrid_mesh.ply")
    cmd = [sys.executable, hybrid_script, "--mesh", mesh_path, "--output", hybrid_out, "--smooth_iters", "3"]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("  ERROR: hybrid_v2.py failed")
        sys.exit(1)
    print(f"  Hybrid mesh -> {hybrid_out}")
    return hybrid_out


def main():
    args = get_args()
    os.makedirs(args.output, exist_ok=True)

    frames_dir = os.path.join(args.output, "frames")
    colmap_dir = os.path.join(args.output, "colmap")
    scene_dir = os.path.join(args.output, "nerf_dataset")
    output_name = os.path.basename(os.path.abspath(args.output))
    workspace = args.workspace or os.path.join(args.nerf2mesh, "output", output_name)

    extract_frames(args.video, frames_dir, args.n_frames)

    if not args.skip_colmap:
        sparse_dir = run_colmap(frames_dir, colmap_dir, args.colmap_path)
    else:
        sparse_dir = os.path.join(colmap_dir, "sparse", "0")
        if not os.path.exists(sparse_dir):
            sparse_dir = os.path.join(colmap_dir, "sparse")
        print(f"\n[Step 2] Skipping COLMAP (using existing: {sparse_dir})")

    os.makedirs(scene_dir, exist_ok=True)
    transforms_json = os.path.join(scene_dir, "transforms_train.json")
    transforms, _, _ = colmap_to_transforms(sparse_dir, transforms_json, args.colmap_path)
    prepare_nerf_dataset(frames_dir, transforms, scene_dir)

    if not args.skip_training:
        mesh_path, workspace = run_nerf2mesh(args, scene_dir, output_name)
    else:
        print(f"\n[Step 5] Skipping training (workspace: {workspace})")
        mesh_path, workspace = ensure_stage0_mesh(args, scene_dir, output_name)

    if args.mesh_crop_from_colmap:
        crop_info = crop_mesh_with_colmap(mesh_path, sparse_dir, args.mesh_crop_margin)
        if crop_info is not None:
            print(
                f"  Cropped mesh with COLMAP bounds -> {crop_info['mesh_path']} "
                f"({crop_info['verts']} verts, {crop_info['faces']} faces)"
            )
        else:
            print("  [WARN] COLMAP-based crop skipped (no usable sparse points or crop became empty)")

    hybrid_path = run_hybrid(mesh_path, args.output)

    curve_dir = os.path.join(args.output, "training_curves")
    stage0_curve = export_training_curves(workspace, 0, curve_dir)
    if stage0_curve is not None:
        print(f"  Stage-0 curve -> {stage0_curve['png']}")

    scene_output_dir = os.path.join(args.output, "scene_output")
    scene_outputs = collect_scene_outputs(scene_output_dir, workspace, scene_dir)
    if scene_outputs["artifacts"].get("rgb_video"):
        print(f"  Scene RGB video -> {scene_outputs['artifacts']['rgb_video']}")
    if scene_outputs["artifacts"].get("depth_video"):
        print(f"  Scene depth video -> {scene_outputs['artifacts']['depth_video']}")

    if args.publish_website:
        manifest_path = publish_showcase_assets(output_name, args.output, workspace, mesh_path, hybrid_path, args.website_dir)
        print(f"  Website manifest -> {manifest_path}")

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Frames extracted : {frames_dir}")
    print(f"  COLMAP output    : {colmap_dir}")
    print(f"  nerf2mesh mesh   : {mesh_path}")
    print(f"  Hybrid mesh      : {hybrid_path}")
    if scene_outputs["artifacts"].get("rgb_video"):
        print(f"  Scene RGB        : {scene_outputs['artifacts']['rgb_video']}")
    if scene_outputs["artifacts"].get("depth_video"):
        print(f"  Scene depth      : {scene_outputs['artifacts']['depth_video']}")
    if args.publish_website:
        print("  nerf_website2 can now load the local showcase artifacts directly.")
    else:
        print("  Scene outputs are saved under scene_output for presentation.")


if __name__ == "__main__":
    main()


