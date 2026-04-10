# Save as fix_train_step.py
with open(r'D:\Projects\nerf2mesh\nerf\utils.py', 'r') as f:
    content = f.read()

# Fix bg_color device mismatch
content = content.replace(
    'gt_rgb = images[..., :3] * gt_mask + bg_color * (1 - gt_mask)',
    'gt_rgb = images[..., :3] * gt_mask + bg_color.to(images.device) * (1 - gt_mask)'
)

with open(r'D:\Projects\nerf2mesh\nerf\utils.py', 'w') as f:
    f.write(content)

import ast
try:
    ast.parse(content)
    print("✅ Fixed! Syntax OK")
except SyntaxError as e:
    print(f"❌ Syntax error: {e}")