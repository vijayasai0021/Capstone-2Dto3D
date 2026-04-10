# Storage Cleanup Report

Date: 2026-04-09

## Preserve First

Keep these before deleting anything:

- `D:\Projects\final_submission_code`
- `D:\Projects\final_submission_code.zip`
- Top-level custom scripts:
  - `D:\Projects\video_pipeline.py`
  - `D:\Projects\chair_robustness_pipeline.py`
  - `D:\Projects\hybrid_mvsnerf_refine.py`
  - `D:\Projects\hybrid_mvsnerf_texture.py`
  - `D:\Projects\hybrid_v2.py`
  - `D:\Projects\mesh_compare.py`
  - `D:\Projects\best_hybrid.py`
  - `D:\Projects\compute_psnr.py`
  - `D:\Projects\convert_srn_to_ngp.py`
  - `D:\Projects\fix.py`

Important local code changes were found in these repos:

- `D:\Projects\mvsnerf`
  - Modified: `data/blender.py`, `models.py`, `opt.py`, `train_mvs_nerf_finetuning_pl.py`
  - Untracked: `patch_models.py`
- `D:\Projects\nerf2mesh`
  - Modified: `main.py`, `meshutils.py`, `nerf/provider.py`, `nerf/renderer.py`, `nerf/utils.py`
  - Also modified encoder/build files and several local helper scripts
- `D:\Projects\tiny-cuda-nn`
  - Modified: `bindings/torch/setup.py`
  - Untracked: `bindings/torch/patch.py`

## Good Candidates To Delete

These are the biggest space users and are usually reproducible:

- `D:\Projects\mvsnerf\mvsnerf_env` (~4.9 GB)
- `D:\Projects\mvsnerf\runs_fine_tuning` (~3.4 GB) if training outputs are not needed
- `D:\Projects\nerf_project\nerf_env` (~4.8 GB)
- `D:\Projects\nerf_project\nerf_synthetic` (~1.2 GB) if dataset can be re-downloaded
- `D:\Projects\nerf_project\srn_chairs` (~0.4 GB) if dataset can be re-downloaded
- `D:\Projects\implicit-3d-reconstruction\venv` (~2.5 GB)
- `D:\Projects\implicit-3d-reconstruction\data` (~3.4 GB) if dataset can be re-downloaded
- `D:\Projects\nerf2mesh\output` (~4.9 GB)
- Any `__pycache__`, `build`, `dist`, `.pytest_cache`, `.mypy_cache`

Other likely deletable data/output folders if you only want to preserve code:

- `D:\Projects\book_scene`
- `D:\Projects\fox_colmap`
- `D:\Projects\fox_scene`
- `D:\Projects\chair_robustness\results`
- `D:\Projects\chair_robustness\subsets`
- `D:\Projects\instant-ngp-data`
- `D:\Projects\hybrid_output`
- `D:\Projects\book_video.mp4` if you no longer need rendered media

## Probably Keep Only If Needed

- Entire upstream repos with no meaningful local code changes after backup:
  - `D:\Projects\torch-ngp`
  - `D:\Projects\tiny-cuda-nn`
  - `D:\Projects\mvsnerf`
  - `D:\Projects\nerf2mesh`

If your custom changes are pushed to GitHub or copied into `final_submission_code`, these full folders can later be removed too.

## Recommended Safe Order

1. Create one clean GitHub repo containing only your custom code and a small README.
2. Do not push large datasets, outputs, checkpoints, environments, or compiled binaries.
3. Keep one offline backup too, such as `final_submission_code.zip` outside `D:\Projects`.
4. Delete virtual environments and output/data folders first.
5. Delete full project clones only after confirming your custom changes are preserved elsewhere.
