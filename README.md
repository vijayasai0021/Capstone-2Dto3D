# Capstone-2Dto3D

Backup repository for the capstone 2D-to-3D reconstruction work.

## What is included

- Main pipeline scripts from `D:\Projects`
- The curated `final_submission_code` package
- Local code changes made inside upstream repos:
  - `mvsnerf`
  - `nerf2mesh`
  - `tiny-cuda-nn`
- `STORAGE_CLEANUP_REPORT.md` for safe cleanup guidance

## Folder layout

- `final_submission_code/`
  - Compact submission-ready package with the final selected files
- `repo_changes/`
  - Local modifications extracted from upstream repositories
- Top-level `*.py`
  - Experiment scripts and orchestration pipelines

## Important note

Large generated assets were intentionally excluded from this backup:

- virtual environments
- training outputs
- checkpoints
- datasets
- compiled binaries
- large rendered media

This keeps the repository small enough to push to GitHub and makes it practical to restore the project later.
