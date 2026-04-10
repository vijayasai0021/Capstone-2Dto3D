
import os
import numpy as np
from PIL import Image

# ── adjust these two paths ──────────────────────────────────────
renders_dir = r"D:\Projects\mvsnerf\runs_fine_tuning\chair_finetune\chair_finetune"
gt_dir      = r"D:\Projects\nerf_project\nerf_synthetic\chair\test"
# ────────────────────────────────────────────────────────────────

def psnr(a, b):
    mse = np.mean((a.astype(np.float32)/255 - b.astype(np.float32)/255)**2)
    return 100.0 if mse == 0 else -10*np.log10(mse)

renders = sorted([f for f in os.listdir(renders_dir) if f.endswith('.png')])
gts     = sorted([f for f in os.listdir(gt_dir)      if f.endswith('.png')])

print(f"Found {len(renders)} renders, {len(gts)} GT images")

psnrs = []
for r, g in zip(renders, gts):
    ir = np.array(Image.open(os.path.join(renders_dir, r)).convert('RGB'))
    ig = np.array(Image.open(os.path.join(gt_dir,      g)).convert('RGB'))
    if ir.shape != ig.shape:
        ir = np.array(Image.fromarray(ir).resize((ig.shape[1], ig.shape[0])))
    p = psnr(ir, ig)
    psnrs.append(p)
    print(f"  {r}  PSNR: {p:.2f} dB")

print(f"\n{'='*40}")
print(f"  Mean PSNR : {np.mean(psnrs):.2f} dB")
print(f"  Best      : {np.max(psnrs):.2f} dB")
print(f"  Worst     : {np.min(psnrs):.2f} dB")
print(f"  Count     : {len(psnrs)} images")