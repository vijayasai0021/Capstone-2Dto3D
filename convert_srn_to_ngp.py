import os, json
import numpy as np
from PIL import Image
import shutil

# ── CONFIG ────────────────────────────────────────────────────────────────────
SRN_CHAIR  = "D:/Projects/implicit-3d-reconstruction/data/srn_chairs/chairs_train/chairs_2.0_train/1a6f615e8b1b5ae4dbbc9440457e303e"
OUT_DIR    = "D:/Projects/torch-ngp/data/chair"

os.makedirs(f"{OUT_DIR}/images", exist_ok=True)

rgb_dir  = f"{SRN_CHAIR}/rgb"
pose_dir = f"{SRN_CHAIR}/pose"
intr_path= f"{SRN_CHAIR}/intrinsics.txt"

# Load intrinsics
with open(intr_path) as f:
    for line in f:
        if line.strip() and not line.startswith("#"):
            vals = [float(x) for x in line.split()]
            fx, fy, cx, cy = vals[:4]
            break

H, W = 128, 128

# Build transforms.json
frames = []
image_files = sorted(os.listdir(rgb_dir))
pose_files  = sorted(os.listdir(pose_dir))

for img_f, pose_f in zip(image_files, pose_files):
    # Copy image
    src = os.path.join(rgb_dir, img_f)
    dst = os.path.join(OUT_DIR, "images", img_f)
    shutil.copy(src, dst)

    # Load pose (SRN = world-to-camera, need camera-to-world)
    pose_w2c = np.loadtxt(os.path.join(pose_dir, pose_f)).reshape(4,4)
    pose_c2w = np.linalg.inv(pose_w2c)

    # Fix coordinate convention for torch-ngp (OpenGL convention)
    # Flip Y and Z axes
    fix = np.diag([1, -1, -1, 1]).astype(np.float64)
    pose_c2w = pose_c2w @ fix

    frames.append({
        "file_path": f"images/{img_f}",
        "transform_matrix": pose_c2w.tolist()
    })

transforms = {
    "fl_x": fx,
    "fl_y": fy,
    "cx": cx,
    "cy": cy,
    "w": W,
    "h": H,
    "frames": frames
}

# Save single transforms.json (torch-ngp will auto split train/val)
with open(f"{OUT_DIR}/transforms.json", "w") as f:
    json.dump(transforms, f, indent=2)

print(f"✅ Saved {len(frames)} frames to {OUT_DIR}")
print(f"   fl_x={fx}, fl_y={fy}, cx={cx}, cy={cy}")
print(f"   Image size: {W}x{H}")