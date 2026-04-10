Final Submission Code Package

Contents
- Main pipeline scripts used in the project
- Modified nerf2mesh source files used for explicit reconstruction and safer mesh export
- Modified MVSNeRF source files used for bounded finetuning on sparse chair subsets
- Hybrid fusion scripts for mesh post-process and MVSNeRF-guided appearance fusion

Notes
- Heavy outputs, checkpoints, datasets, videos, and virtual environments are intentionally excluded.
- Key final artifact logic:
  - Explicit geometry from nerf2mesh
  - MVSNeRF branch for learned appearance support
  - Hybrid fusion via hybrid_mvsnerf_texture.py
