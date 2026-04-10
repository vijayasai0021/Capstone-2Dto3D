import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh


BLENDER2OPENCV = np.array(
    [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
    dtype=np.float64,
)


def parse_args():
    p = argparse.ArgumentParser("Texture explicit mesh with MVSNeRF predicted RGB")
    p.add_argument("--mesh", required=True)
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--mvsnerf_preview_dir", required=True)
    p.add_argument("--preview_prefix", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mask_threshold", type=int, default=245)
    p.add_argument("--fallback_gray", type=int, default=180)
    return p.parse_args()


def load_frames(dataset_dir):
    payload = json.loads((Path(dataset_dir) / "transforms_train.json").read_text(encoding="utf-8"))
    return payload["camera_angle_x"], payload["frames"]


def load_pred_images(preview_dir, prefix, threshold):
    preview_dir = Path(preview_dir)
    images = sorted(preview_dir.glob(f"{prefix}_*.png"))
    if not images:
        raise FileNotFoundError(f"No preview images found for prefix {prefix} in {preview_dir}")

    loaded = []
    for img_path in images:
        img = np.array(Image.open(img_path).convert("RGB"))
        quarter = img.shape[1] // 4
        pred = img[:, quarter : 2 * quarter]
        mask = np.any(pred < threshold, axis=2)
        loaded.append((img_path, pred, mask))
    return loaded


def project_points(points, c2w, camera_angle_x, image_wh):
    w, h = image_wh
    focal = 0.5 * w / math.tan(0.5 * camera_angle_x)
    pose = c2w @ BLENDER2OPENCV
    w2c = np.linalg.inv(pose)

    pts_h = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    cam = (w2c @ pts_h.T).T[:, :3]
    z = cam[:, 2]
    valid = z > 1e-6

    u = focal * (cam[:, 0] / np.maximum(z, 1e-6)) + (w * 0.5)
    v = focal * (cam[:, 1] / np.maximum(z, 1e-6)) + (h * 0.5)
    return u, v, valid


def assign_vertex_colors(mesh, frames, camera_angle_x, pred_images, fallback_gray):
    vertices = mesh.vertices.copy()
    color_sum = np.zeros((len(vertices), 3), dtype=np.float64)
    color_count = np.zeros(len(vertices), dtype=np.int32)

    usable = min(len(frames), len(pred_images))
    for idx in range(usable):
        _, pred, mask = pred_images[idx]
        h, w, _ = pred.shape
        c2w = np.array(frames[idx]["transform_matrix"], dtype=np.float64)
        u, v, valid = project_points(vertices, c2w, camera_angle_x, (w, h))
        ui = np.round(u).astype(np.int32)
        vi = np.round(v).astype(np.int32)
        inside = valid & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        supported = np.zeros(len(vertices), dtype=bool)
        supported[inside] = mask[vi[inside], ui[inside]]
        if np.any(supported):
            colors = pred[vi[supported], ui[supported]].astype(np.float64)
            color_sum[supported] += colors
            color_count[supported] += 1

    vertex_colors = np.full((len(vertices), 4), fallback_gray, dtype=np.uint8)
    vertex_colors[:, 3] = 255
    supported = color_count > 0
    if np.any(supported):
        averaged = np.clip(color_sum[supported] / color_count[supported, None], 0, 255)
        vertex_colors[supported, :3] = averaged.astype(np.uint8)
    return vertex_colors, int(supported.sum())


def main():
    args = parse_args()
    mesh = trimesh.load(args.mesh, force="mesh")
    camera_angle_x, frames = load_frames(args.dataset_dir)
    pred_images = load_pred_images(args.mvsnerf_preview_dir, args.preview_prefix, args.mask_threshold)
    colors, supported = assign_vertex_colors(mesh, frames, camera_angle_x, pred_images, args.fallback_gray)

    colored = trimesh.Trimesh(
        vertices=mesh.vertices.copy(),
        faces=mesh.faces.copy(),
        vertex_colors=colors,
        process=False,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    colored.export(out_path)

    print(f"[INFO] Vertex colors assigned from MVSNeRF views: {supported:,}/{len(mesh.vertices):,}")
    print(f"[INFO] Saved textured hybrid mesh -> {out_path}")


if __name__ == "__main__":
    main()
