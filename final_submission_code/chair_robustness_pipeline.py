import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_DATASET = r"D:\Projects\nerf_project\nerf_synthetic\chair"
DEFAULT_NERF2MESH = r"D:\Projects\nerf2mesh"
DEFAULT_HYBRID = r"D:\Projects\hybrid_v2.py"
DEFAULT_MVSNERF = r"D:\Projects\mvsnerf"
DEFAULT_SYSTEM_PYTHON = r"C:\Users\vijay\AppData\Local\Programs\Python\Python311\python.exe"
DEFAULT_OUTPUT = r"D:\Projects\chair_robustness"


def parse_args():
    p = argparse.ArgumentParser("Chair robustness experiment")
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="Path to full chair nerf-synthetic dataset")
    p.add_argument("--output", default=DEFAULT_OUTPUT, help="Output root for subsets and results")
    p.add_argument("--nerf2mesh", default=DEFAULT_NERF2MESH, help="Path to nerf2mesh repo")
    p.add_argument("--hybrid_script", default=DEFAULT_HYBRID, help="Path to hybrid_v2.py")
    p.add_argument("--hybrid_python", default=DEFAULT_SYSTEM_PYTHON, help="Python executable for hybrid_v2.py")
    p.add_argument("--mvsnerf", default=DEFAULT_MVSNERF, help="Path to MVSNeRF repo")
    p.add_argument("--subset_sizes", nargs="+", type=int, default=[100, 50, 25], help="Train-image counts to test")
    p.add_argument("--iters", type=int, default=20000, help="Stage-0 iterations for explicit training")
    p.add_argument("--bound", type=float, default=1.0, help="Scene bound for nerf_synthetic chair")
    p.add_argument("--scale", type=float, default=0.8, help="Camera scale for nerf_synthetic chair")
    p.add_argument("--downscale", type=int, default=1, help="Training downscale")
    p.add_argument("--num_rays", type=int, default=512, help="num_rays for training")
    p.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    p.add_argument("--mvsnerf_epochs", type=int, default=1, help="Per-scene MVSNeRF finetuning epochs")
    p.add_argument("--mvsnerf_batch_size", type=int, default=1024, help="MVSNeRF batch size")
    p.add_argument("--mvsnerf_samples", type=int, default=128, help="MVSNeRF coarse samples")
    p.add_argument("--mvsnerf_imgscale_test", type=float, default=0.24, help="Validation/render resolution scale for MVSNeRF; 800*scale must be divisible by 32")
    p.add_argument("--mvsnerf_val_check_interval", type=int, default=4000, help="MVSNeRF validation interval in training steps")
    p.add_argument("--mvsnerf_num_sanity_val_steps", type=int, default=0, help="MVSNeRF sanity validation steps")
    p.add_argument("--mvsnerf_limit_val_batches", type=int, default=2, help="Max validation images per MVSNeRF validation pass")
    p.add_argument("--mvsnerf_limit_train_batches", type=int, default=300, help="Max train batches per epoch for MVSNeRF")
    p.add_argument("--mvsnerf_max_steps", type=int, default=300, help="Hard cap on total MVSNeRF training steps")
    p.add_argument("--mvsnerf_env_python", default="", help="Optional python.exe for the MVSNeRF env")
    p.add_argument("--prepare_only", action="store_true", help="Only create subset datasets")
    p.add_argument("--skip_explicit", action="store_true", help="Skip nerf2mesh explicit training/export")
    p.add_argument("--skip_hybrid", action="store_true", help="Skip hybrid post-process")
    p.add_argument("--skip_mvsnerf", action="store_true", help="Skip MVSNeRF finetuning branch")
    p.add_argument("--resume", action="store_true", help="Resume nerf2mesh from latest checkpoint if available")
    return p.parse_args()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def evenly_sample(items, k):
    if k >= len(items):
        return list(items)
    if k <= 1:
        return [items[0]]
    indices = [round(i * (len(items) - 1) / (k - 1)) for i in range(k)]
    # preserve order while removing duplicate rounded indices
    seen = set()
    sampled = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            sampled.append(items[idx])
    return sampled


def prepare_subset_dataset(dataset_root, subset_root, subset_size):
    dataset_root = Path(dataset_root)
    subset_root = Path(subset_root)
    subset_root.mkdir(parents=True, exist_ok=True)

    train_json = load_json(dataset_root / "transforms_train.json")
    val_json = load_json(dataset_root / "transforms_val.json")
    test_json = load_json(dataset_root / "transforms_test.json")

    train_frames = sorted(train_json["frames"], key=lambda f: f["file_path"])
    sampled_frames = evenly_sample(train_frames, subset_size)
    sampled_names = set()
    for frame in sampled_frames:
        name = Path(frame["file_path"]).name
        if Path(name).suffix == "":
            name = f"{name}.png"
        sampled_names.add(name)

    for split in ["train", "val", "test"]:
        (subset_root / split).mkdir(exist_ok=True)

    for split in ["val", "test"]:
        src_dir = dataset_root / split
        dst_dir = subset_root / split
        for src in src_dir.iterdir():
            if src.is_file():
                shutil.copy2(src, dst_dir / src.name)

    src_train = dataset_root / "train"
    dst_train = subset_root / "train"
    for name in sampled_names:
        shutil.copy2(src_train / name, dst_train / name)

    subset_train_json = dict(train_json)
    subset_train_json["frames"] = sampled_frames

    save_json(subset_root / "transforms_train.json", subset_train_json)
    save_json(subset_root / "transforms_val.json", val_json)
    save_json(subset_root / "transforms_test.json", test_json)

    return {
        "subset_size": subset_size,
        "subset_root": str(subset_root),
        "train_images": len(sampled_frames),
        "train_image_names": sorted(sampled_names),
    }


def run_command(cmd, cwd=None, env=None):
    print("  Running:", " ".join(map(str, cmd)))
    result = subprocess.run(cmd, cwd=cwd, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}")


def find_latest_checkpoint(workspace):
    ckpt_dir = Path(workspace) / "checkpoints"
    if not ckpt_dir.is_dir():
        return None
    items = sorted(ckpt_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime)
    return str(items[-1]) if items else None


def find_existing_mesh(workspace):
    mesh_path = Path(workspace) / "mesh_stage0" / "mesh_0.ply"
    return str(mesh_path) if mesh_path.exists() else None


def run_explicit(args, subset_root, workspace):
    env = os.environ.copy()
    env["TORCH_EXTENSIONS_DIR"] = str(Path(workspace) / "torch_extensions")
    ckpt_mode = "latest" if (args.resume and find_latest_checkpoint(workspace)) else "scratch"
    cmd = [
        sys.executable,
        str(Path(args.nerf2mesh) / "main.py"),
        str(subset_root),
        "--workspace",
        str(workspace),
        "--stage",
        "0",
        "--iters",
        str(args.iters),
        "--downscale",
        str(args.downscale),
        "--bound",
        str(args.bound),
        "--scale",
        str(args.scale),
        "--lr",
        str(args.lr),
        "--num_rays",
        str(args.num_rays),
        "--ckpt",
        ckpt_mode,
    ]
    run_command(cmd, cwd=args.nerf2mesh, env=env)

    export_cmd = [
        sys.executable,
        str(Path(args.nerf2mesh) / "main.py"),
        str(subset_root),
        "--workspace",
        str(workspace),
        "--stage",
        "0",
        "--test",
        "--test_no_video",
        "--bound",
        str(args.bound),
        "--scale",
        str(args.scale),
        "--ckpt",
        "latest",
    ]
    run_command(export_cmd, cwd=args.nerf2mesh, env=env)

    mesh_path = Path(workspace) / "mesh_stage0" / "mesh_0.ply"
    if not mesh_path.exists():
        raise RuntimeError(f"Expected mesh not found: {mesh_path}")
    return str(mesh_path)


def run_hybrid(args, mesh_path, subset_result_dir):
    hybrid_path = Path(subset_result_dir) / "hybrid_mesh.ply"
    cmd = [
        args.hybrid_python,
        args.hybrid_script,
        "--mesh",
        mesh_path,
        "--output",
        str(hybrid_path),
        "--smooth_iters",
        "3",
    ]
    run_command(cmd)
    return str(hybrid_path)


def latest_file(path, pattern):
    items = sorted(Path(path).glob(pattern), key=lambda p: p.stat().st_mtime)
    return items[-1] if items else None


def run_mvsnerf(args, subset_root, subset_name, subset_result_dir):
    mvsnerf_root = Path(args.mvsnerf)
    python_exe = args.mvsnerf_env_python or str(mvsnerf_root / "mvsnerf_env" / "Scripts" / "python.exe")
    ckpt_path = mvsnerf_root / "ckpts" / "mvsnerf-v0.tar"
    expname = f"{subset_name}_mvsnerf"
    train_cap = min(v for v in [args.mvsnerf_limit_train_batches, args.mvsnerf_max_steps] if v > 0) if (args.mvsnerf_limit_train_batches > 0 or args.mvsnerf_max_steps > 0) else 0
    val_check_interval = args.mvsnerf_val_check_interval
    if train_cap > 0:
        val_check_interval = max(1, min(val_check_interval, train_cap))

    cmd = [
        python_exe,
        str(mvsnerf_root / "train_mvs_nerf_finetuning_pl.py"),
        "--dataset_name",
        "blender",
        "--datadir",
        str(subset_root),
        "--expname",
        expname,
        "--with_rgb_loss",
        "--batch_size",
        str(args.mvsnerf_batch_size),
        "--num_epochs",
        str(args.mvsnerf_epochs),
        "--imgScale_test",
        str(args.mvsnerf_imgscale_test),
        "--white_bkgd",
        "--pad",
        "0",
        "--N_samples",
        str(args.mvsnerf_samples),
        "--ckpt",
        str(ckpt_path),
        "--N_vis",
        "1",
        "--val_check_interval",
        str(val_check_interval),
        "--num_sanity_val_steps",
        str(args.mvsnerf_num_sanity_val_steps),
        "--limit_val_batches",
        str(args.mvsnerf_limit_val_batches),
        "--limit_train_batches",
        str(args.mvsnerf_limit_train_batches),
        "--max_steps",
        str(args.mvsnerf_max_steps),
    ]
    run_command(cmd, cwd=mvsnerf_root)

    run_root = mvsnerf_root / "runs_fine_tuning" / expname
    render_dir = run_root / expname
    ckpt_dir = run_root / "ckpts"
    result_root = Path(subset_result_dir) / "mvsnerf"
    result_root.mkdir(parents=True, exist_ok=True)

    latest_ckpt = latest_file(ckpt_dir, "*.tar")
    latest_render = latest_file(render_dir, "*.png")
    if latest_ckpt is not None:
        shutil.copy2(latest_ckpt, result_root / latest_ckpt.name)
    if latest_render is not None:
        shutil.copy2(latest_render, result_root / latest_render.name)

    return {
        "expname": expname,
        "run_dir": str(run_root),
        "render_dir": str(render_dir),
        "checkpoint": str(latest_ckpt) if latest_ckpt is not None else None,
        "preview_image": str(latest_render) if latest_render is not None else None,
        "copied_checkpoint": str(result_root / latest_ckpt.name) if latest_ckpt is not None else None,
        "copied_preview_image": str(result_root / latest_render.name) if latest_render is not None else None,
    }


def main():
    args = parse_args()
    output_root = Path(args.output)
    subsets_root = output_root / "subsets"
    results_root = output_root / "results"
    subsets_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    summary = {
        "dataset": args.dataset,
        "subset_sizes": args.subset_sizes,
        "runs": [],
        "notes": {
            "explicit": "nerf2mesh stage-0 mesh export",
            "hybrid_mesh_post": "current hybrid_v2 mesh post-process only",
            "mvsnerf": "per-scene MVSNeRF finetuning branch on the same subset",
        },
    }

    for subset_size in args.subset_sizes:
        subset_name = f"chair_{subset_size}"
        subset_root = subsets_root / subset_name
        result_dir = results_root / subset_name
        result_dir.mkdir(parents=True, exist_ok=True)

        subset_info = prepare_subset_dataset(args.dataset, subset_root, subset_size)
        run_info = {
            "name": subset_name,
            "subset_size": subset_size,
            "dataset_dir": str(subset_root),
            "result_dir": str(result_dir),
            "explicit_workspace": str(result_dir / "explicit_workspace"),
            "explicit_mesh": find_existing_mesh(result_dir / "explicit_workspace"),
            "hybrid_mesh": None,
            "mvsnerf": None,
        }

        if not args.prepare_only and not args.skip_explicit:
            mesh_path = run_explicit(args, subset_root, result_dir / "explicit_workspace")
            run_info["explicit_mesh"] = mesh_path

        if not args.prepare_only and not args.skip_mvsnerf:
            run_info["mvsnerf"] = run_mvsnerf(args, subset_root, subset_name, result_dir)

        if (
            not args.prepare_only
            and not args.skip_hybrid
            and run_info["explicit_mesh"] is not None
        ):
            hybrid_path = run_hybrid(args, run_info["explicit_mesh"], result_dir)
            run_info["hybrid_mesh"] = hybrid_path

        run_info.update(subset_info)
        summary["runs"].append(run_info)
        save_json(result_dir / "run_summary.json", run_info)

    save_json(output_root / "chair_robustness_summary.json", summary)
    print("\nChair robustness setup complete.")
    print(f"Summary -> {output_root / 'chair_robustness_summary.json'}")


if __name__ == "__main__":
    main()
