import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import trimesh


BLENDER2OPENCV = np.array(
    [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
    dtype=np.float64,
)


def parse_args():
    p = argparse.ArgumentParser("Hybrid refinement with MVSNeRF support masks")
    p.add_argument("--mesh", required=True, help="Explicit mesh path")
    p.add_argument("--dataset_dir", required=True, help="Subset dataset directory with transforms_train.json")
    p.add_argument("--mvsnerf_preview_dir", required=True, help="Directory with MVSNeRF preview pngs")
    p.add_argument("--preview_prefix", required=True, help="Preview step prefix, e.g. 00000299")
    p.add_argument("--output", required=True, help="Output refined mesh path")
    p.add_argument("--mask_threshold", type=int, default=245, help="Pixels darker than this are treated as foreground")
    p.add_argument("--min_supported_views", type=int, default=1, help="Minimum supporting views for a face centroid")
    p.add_argument("--keep_largest_component", action="store_true", help="Keep only the largest connected component after filtering")
    return p.parse_args()


def load_frames(dataset_dir):
    payload = json.loads((Path(dataset_dir) / "transforms_train.json").read_text(encoding="utf-8"))
    return payload["camera_angle_x"], payload["frames"]


def load_pred_masks(preview_dir, prefix, threshold):
    preview_dir = Path(preview_dir)
    images = sorted(preview_dir.glob(f"{prefix}_*.png"))
    if not images:
        raise FileNotFoundError(f"No preview images found for prefix {prefix} in {preview_dir}")

    masks = []
    for img_path in images:
        img = np.array(Image.open(img_path).convert("RGB"))
        h, w, _ = img.shape
        quarter = w // 4
        pred = img[:, quarter : 2 * quarter]
        # White background is the dominant synthetic background; keep non-white support.
        fg = np.any(pred < threshold, axis=2)
        fg = ndimage.binary_closing(fg, iterations=2)
        fg = ndimage.binary_fill_holes(fg)
        masks.append((img_path, pred, fg.astype(bool)))
    return masks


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


def keep_faces_with_mvs_support(mesh, frames, camera_angle_x, masks, min_supported_views):
    faces = mesh.faces.copy()
    vertices = mesh.vertices.copy()
    centroids = vertices[faces].mean(axis=1)
    support = np.zeros(len(faces), dtype=np.int32)

    usable = min(len(frames), len(masks))
    for idx in range(usable):
        _, _, fg = masks[idx]
        h, w = fg.shape
        c2w = np.array(frames[idx]["transform_matrix"], dtype=np.float64)
        u, v, valid = project_points(centroids, c2w, camera_angle_x, (w, h))
        ui = np.round(u).astype(np.int32)
        vi = np.round(v).astype(np.int32)
        inside = valid & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        hit = np.zeros(len(faces), dtype=bool)
        hit[inside] = fg[vi[inside], ui[inside]]
        support += hit.astype(np.int32)

    keep = support >= min_supported_views
    filtered = trimesh.Trimesh(vertices=vertices, faces=faces[keep], process=False)
    filtered.remove_unreferenced_vertices()
    return filtered, int(keep.sum()), len(faces)


def maybe_keep_largest_component(mesh):
    components = mesh.split(only_watertight=False)
    if not components:
        return mesh
    return max(components, key=lambda comp: len(comp.faces))


def main():
    args = parse_args()
    mesh = trimesh.load(args.mesh, force="mesh")
    camera_angle_x, frames = load_frames(args.dataset_dir)
    masks = load_pred_masks(args.mvsnerf_preview_dir, args.preview_prefix, args.mask_threshold)

    refined, kept_faces, total_faces = keep_faces_with_mvs_support(
        mesh,
        frames,
        camera_angle_x,
        masks,
        args.min_supported_views,
    )
    if args.keep_largest_component:
        refined = maybe_keep_largest_component(refined)

    refined.update_faces(refined.nondegenerate_faces())
    refined.update_faces(refined.unique_faces())
    refined.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(refined)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    refined.export(out_path)

    print(f"[INFO] MVSNeRF-assisted refine: faces {total_faces:,} -> {kept_faces:,}")
    print(f"[INFO] Saved refined mesh -> {out_path}")


if __name__ == "__main__":
    main()
