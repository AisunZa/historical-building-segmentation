from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# EXTEND THE COMPLETED 75-EPOCH FINAL V6 RUNS TO 100 EPOCHS
# =============================================================================
#
# Scientific intent:
#   - The 75-epoch stage is already complete.
#   - 5/9 runs selected their best source-validation checkpoint in epochs 71-75.
#   - Therefore extend ALL 9 runs equally to 100 epochs.
#   - Do NOT change masks, source split, normalization, model, LR, seed, or metric.
#   - Do NOT choose this extension based on target performance.
#   - Resume from epoch 75; do not retrain epochs 1-75.
#
# This script:
#   1) copies each completed 75-epoch result folder to a new 100-epoch folder,
#   2) generates 100-epoch versions of the 9 training scripts,
#   3) resumes each run from epoch 76,
#   4) summarizes mean ± SD and checks whether 100 epochs is sufficient.
#
# Put this file in:
#   C:\Users\Surface\Desktop\lessons\1goal\article\first
#
# Expected existing folders:
#   final_multiseed75_scripts/
#   cross_epoch_final_multiseed75/
#
# Usage:
#   python extend_final_v6_multiseed100_runner.py --mode prepare
#   python extend_final_v6_multiseed100_runner.py --mode run
#   python extend_final_v6_multiseed100_runner.py --mode summarize
#   python extend_final_v6_multiseed100_runner.py --mode all
#
# IMPORTANT:
#   Training mode refuses to start if CUDA is unavailable, to avoid accidentally
#   continuing these long final runs on CPU.
# =============================================================================


ROOT = Path(__file__).resolve().parent

SOURCES: Tuple[int, ...] = (1961, 1978, 1990)
SEEDS: Tuple[int, ...] = (42, 123, 2026)

OLD_EPOCHS = 75
NEW_EPOCHS = 100
NEW_PATIENCE = 100

OLD_SCRIPT_DIR = ROOT / "final_multiseed75_scripts"
NEW_SCRIPT_DIR = ROOT / "final_multiseed100_scripts"

OLD_RESULT_ROOT = ROOT / "cross_epoch_final_multiseed75"
NEW_RESULT_ROOT = ROOT / "cross_epoch_final_multiseed100"

SUMMARY_DIR = ROOT / "cross_epoch_final_multiseed100_summary"

OLD_SCRIPT_PATTERN = (
    "v6_final75_source{source}_seed{seed}_balanced10_excl41.py"
)
NEW_SCRIPT_PATTERN = (
    "v6_final100_source{source}_seed{seed}_balanced10_excl41.py"
)

for p in (NEW_SCRIPT_DIR, NEW_RESULT_ROOT, SUMMARY_DIR):
    p.mkdir(parents=True, exist_ok=True)


# =============================================================================
# HELPERS
# =============================================================================

def old_script(source: int, seed: int) -> Path:
    return OLD_SCRIPT_DIR / OLD_SCRIPT_PATTERN.format(
        source=source,
        seed=seed,
    )


def new_script(source: int, seed: int) -> Path:
    return NEW_SCRIPT_DIR / NEW_SCRIPT_PATTERN.format(
        source=source,
        seed=seed,
    )


def old_result_dir(source: int, seed: int) -> Path:
    return OLD_RESULT_ROOT / f"source{source}_seed{seed}"


def new_result_dir(source: int, seed: int) -> Path:
    return NEW_RESULT_ROOT / f"source{source}_seed{seed}"


def history_max_epoch(folder: Path) -> float:
    p = folder / "training_history.csv"
    if not p.exists():
        return np.nan
    try:
        df = pd.read_csv(p)
        if "epoch" not in df.columns or df.empty:
            return np.nan
        return float(pd.to_numeric(df["epoch"], errors="coerce").max())
    except Exception:
        return np.nan


def run_is_100_complete(source: int, seed: int) -> bool:
    folder = new_result_dir(source, seed)
    max_epoch = history_max_epoch(folder)
    return (
        np.isfinite(max_epoch)
        and max_epoch >= NEW_EPOCHS
        and (folder / "cross_epoch_final_by_year.csv").exists()
        and (folder / "cross_epoch_final_summary.json").exists()
    )


def patch_once(
    text: str,
    pattern: str,
    replacement: str,
    description: str,
) -> str:
    new_text, n = re.subn(
        pattern,
        replacement,
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        raise RuntimeError(
            f"Could not uniquely patch {description}; matches={n}"
        )
    return new_text


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


# =============================================================================
# PREPARE / CLONE
# =============================================================================

def verify_old_run(source: int, seed: int) -> None:
    folder = old_result_dir(source, seed)
    if not folder.exists():
        raise FileNotFoundError(f"Missing 75-epoch folder: {folder}")

    max_epoch = history_max_epoch(folder)
    if not np.isfinite(max_epoch) or max_epoch < OLD_EPOCHS:
        raise RuntimeError(
            f"75-epoch run is incomplete for source={source}, seed={seed}. "
            f"training_history max epoch={max_epoch}"
        )

    if not (folder / "last_checkpoint.pt").exists():
        raise RuntimeError(
            f"Missing last_checkpoint.pt for source={source}, seed={seed}"
        )


def clone_75_to_100(source: int, seed: int) -> None:
    src = old_result_dir(source, seed)
    dst = new_result_dir(source, seed)

    verify_old_run(source, seed)

    if not dst.exists():
        shutil.copytree(src, dst)
        print(
            f"Cloned source={source}, seed={seed}: "
            f"epoch {OLD_EPOCHS} state -> new 100-epoch folder"
        )
    else:
        max_epoch = history_max_epoch(dst)
        print(
            f"100-epoch folder already exists for source={source}, seed={seed}; "
            f"current max epoch={max_epoch}"
        )


def generate_100_script(source: int, seed: int) -> Path:
    src = old_script(source, seed)
    if not src.exists():
        raise FileNotFoundError(
            f"Missing generated 75-epoch script:\n{src}\n"
            "Keep the final_multiseed75_scripts folder beside this runner."
        )

    text = src.read_text(encoding="utf-8")

    # Keep all scientific settings fixed; only output folder and max budget change.
    text = patch_once(
        text,
        r'^\s*output_dir_name:\s*str\s*=\s*"[^"]+"\s*$',
        (
            f'    output_dir_name: str = '
            f'"cross_epoch_final_multiseed100/source{source}_seed{seed}"'
        ),
        "output_dir_name",
    )

    text = patch_once(
        text,
        r"^\s*epochs:\s*int\s*=\s*\d+\s*$",
        f"    epochs: int = {NEW_EPOCHS}",
        "epochs",
    )

    text = patch_once(
        text,
        r"^\s*early_stopping_patience:\s*int\s*=\s*\d+\s*$",
        f"    early_stopping_patience: int = {NEW_PATIENCE}",
        "early_stopping_patience",
    )

    # Unique metadata only; does not affect learning.
    text = re.sub(
        r'"experiment_id"\s*:\s*"[^"]+"',
        (
            f'"experiment_id": '
            f'"CE{source}_V6_FINAL100_SEED{seed}_BAL10_EXCL41"'
        ),
        text,
        count=1,
    )

    if re.search(r'"label"\s*:\s*"[^"]+"', text):
        text = re.sub(
            r'"label"\s*:\s*"[^"]+"',
            (
                f'"label": "V6 final-100 balanced-10 source {source}, '
                f'training seed {seed}, corrected years, mask41 excluded"'
            ),
            text,
            count=1,
        )

    text = text.replace("FINAL75", "FINAL100")
    text = text.replace("final-75", "final-100")
    text = text.replace("75-epoch", "100-epoch")

    # Static safety checks: these must remain unchanged.
    required = [
        f"source_year: int = {source}",
        f"seed: int = {seed}",
        "balanced_source_train_count: int = 10",
        "balanced_subset_seed: int = 42",
        "excluded_masks: Tuple[int, ...] = (41,)",
        f"epochs: int = {NEW_EPOCHS}",
        f"early_stopping_patience: int = {NEW_PATIENCE}",
    ]
    for item in required:
        if item not in text:
            raise RuntimeError(
                f"Generated script failed safety check: {item}"
            )

    out = new_script(source, seed)
    compile(text, str(out), "exec")
    out.write_text(text, encoding="utf-8")
    return out


def prepare_all() -> None:
    print("=" * 84)
    print("PREPARING 75 -> 100 EPOCH EXTENSION")
    print("=" * 84)
    print(
        "Only the maximum epoch budget changes. "
        "All masks, seeds, model settings and source-only selection remain fixed."
    )
    print()

    for source in SOURCES:
        for seed in SEEDS:
            clone_75_to_100(source, seed)
            script = generate_100_script(source, seed)
            print(f"Generated: {script.name}")

    print("\nPreparation complete.")
    print("New scripts:", NEW_SCRIPT_DIR)
    print("New result root:", NEW_RESULT_ROOT)


# =============================================================================
# CUDA PREFLIGHT
# =============================================================================

def require_cuda() -> None:
    try:
        import torch
    except Exception as e:
        raise RuntimeError(
            f"Could not import PyTorch for CUDA preflight: {e}"
        )

    print("\nCUDA PREFLIGHT")
    print("-" * 84)
    print("Torch:", torch.__version__)
    print("CUDA build:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError(
            "\nCUDA is not available. Training has NOT started.\n"
            "Fix the NVIDIA driver / nvidia-smi issue first, then rerun this command.\n"
            "The prepare and summarize modes are safe without CUDA."
        )

    print("GPU:", torch.cuda.get_device_name(0))


# =============================================================================
# RUN
# =============================================================================

def run_one(source: int, seed: int) -> None:
    if run_is_100_complete(source, seed):
        print(
            f"SKIP complete: source={source}, seed={seed}, epoch={NEW_EPOCHS}"
        )
        return

    script = new_script(source, seed)
    if not script.exists():
        prepare_all()

    start_epoch = history_max_epoch(new_result_dir(source, seed))
    print("\n" + "=" * 84)
    print(
        f"RESUME source={source}, seed={seed}: "
        f"currently through epoch {start_epoch}; target={NEW_EPOCHS}"
    )
    print("=" * 84)

    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(ROOT),
    )

    if completed.returncode != 0:
        raise RuntimeError(
            f"Run failed: source={source}, seed={seed}, "
            f"returncode={completed.returncode}"
        )


def run_all() -> None:
    prepare_all()
    require_cuda()

    for source in SOURCES:
        for seed in SEEDS:
            run_one(source, seed)

    print("\nAll requested 100-epoch extensions are complete.")


# =============================================================================
# SUMMARIZE
# =============================================================================

def selected_epoch_from_run(folder: Path) -> float:
    summary = read_json(folder / "cross_epoch_final_summary.json")
    for key in (
        "selected_epoch",
        "best_epoch",
        "checkpoint_epoch",
        "selected_checkpoint_epoch",
    ):
        if key in summary:
            try:
                return float(summary[key])
            except Exception:
                pass
    return np.nan


def summarize() -> None:
    status_rows: List[dict] = []
    result_frames: List[pd.DataFrame] = []

    for source in SOURCES:
        for seed in SEEDS:
            folder = new_result_dir(source, seed)
            max_epoch = history_max_epoch(folder)
            selected_epoch = selected_epoch_from_run(folder)

            final_csv = folder / "cross_epoch_final_by_year.csv"

            status_rows.append(
                {
                    "source_year": source,
                    "seed": seed,
                    "completed_epoch": max_epoch,
                    "selected_epoch": selected_epoch,
                    "complete_100": run_is_100_complete(source, seed),
                }
            )

            if run_is_100_complete(source, seed):
                df = pd.read_csv(final_csv).copy()
                df["source_year"] = df["source_year"].astype(int)
                df["evaluation_year"] = df["evaluation_year"].astype(int)
                df["training_seed"] = seed
                df["selected_epoch"] = selected_epoch
                result_frames.append(df)

    status = pd.DataFrame(status_rows)
    status.to_csv(
        SUMMARY_DIR / "run_status_100.csv",
        index=False,
    )

    if not result_frames:
        print("No completed 100-epoch runs found yet.")
        print(status.to_string(index=False))
        return

    all_results = pd.concat(result_frames, ignore_index=True)
    all_results.to_csv(
        SUMMARY_DIR / "all_results_long_100.csv",
        index=False,
    )

    unseen = all_results[
        all_results["evaluation_year"] != all_results["source_year"]
    ].copy()

    per_seed = (
        unseen.groupby(["source_year", "training_seed"], as_index=False)
        .agg(
            mean_unseen_f1=("f1", "mean"),
            mean_unseen_iou=("iou", "mean"),
            mean_unseen_boundary_f1=("boundary_f1", "mean"),
            mean_unseen_combined=("combined_score", "mean"),
            selected_epoch=("selected_epoch", "first"),
        )
        .sort_values(["source_year", "training_seed"])
    )
    per_seed.to_csv(
        SUMMARY_DIR / "per_seed_unseen_summary_100.csv",
        index=False,
    )

    summary = (
        per_seed.groupby("source_year", as_index=False)
        .agg(
            n_seeds=("training_seed", "nunique"),
            mean_unseen_f1=("mean_unseen_f1", "mean"),
            sd_unseen_f1=("mean_unseen_f1", "std"),
            mean_unseen_iou=("mean_unseen_iou", "mean"),
            sd_unseen_iou=("mean_unseen_iou", "std"),
            mean_unseen_boundary_f1=("mean_unseen_boundary_f1", "mean"),
            sd_unseen_boundary_f1=("mean_unseen_boundary_f1", "std"),
            mean_unseen_combined=("mean_unseen_combined", "mean"),
            sd_unseen_combined=("mean_unseen_combined", "std"),
        )
        .sort_values("mean_unseen_f1", ascending=False)
    )
    summary.to_csv(
        SUMMARY_DIR / "source_summary_mean_std_100.csv",
        index=False,
    )

    transfer = (
        all_results.groupby(
            ["source_year", "evaluation_year"],
            as_index=False,
        )
        .agg(
            n_seeds=("training_seed", "nunique"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            iou_mean=("iou", "mean"),
            iou_std=("iou", "std"),
            boundary_f1_mean=("boundary_f1", "mean"),
            boundary_f1_std=("boundary_f1", "std"),
            combined_mean=("combined_score", "mean"),
            combined_std=("combined_score", "std"),
        )
        .sort_values(["source_year", "evaluation_year"])
    )
    transfer.to_csv(
        SUMMARY_DIR / "transfer_mean_std_100.csv",
        index=False,
    )

    complete_status = status[status["complete_100"] == True].copy()
    complete_status["selected_in_last_5"] = (
        complete_status["selected_epoch"] >= (NEW_EPOCHS - 4)
    )
    complete_status.to_csv(
        SUMMARY_DIR / "selected_epoch_diagnostic_100.csv",
        index=False,
    )

    near_end = int(
        complete_status["selected_in_last_5"].fillna(False).sum()
    )
    n_complete = len(complete_status)

    print("\n" + "=" * 84)
    print("FINAL 100-EPOCH MULTI-SEED SUMMARY")
    print("=" * 84)
    print(summary.to_string(index=False))
    print()
    print("Selected epochs:")
    print(
        complete_status[
            ["source_year", "seed", "selected_epoch", "selected_in_last_5"]
        ].to_string(index=False)
    )
    print()
    print(
        f"Selected in epochs 96-100: {near_end}/{n_complete} completed runs"
    )

    if n_complete == 9:
        if near_end >= 3:
            print(
                "\nSeveral runs are still selecting at the boundary of the "
                "100-epoch budget. Do not use target scores to decide what to do. "
                "Review source-validation convergence before any further extension."
            )
        else:
            print(
                "\n100 epochs is adequate by the predeclared boundary rule. "
                "Freeze the final models and proceed to the independent common-area test."
            )
    else:
        print(
            "\nNot all 9 runs are complete yet; finish them before deciding."
        )

    print("\nSaved summary files to:")
    print(SUMMARY_DIR)


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("prepare", "run", "summarize", "all"),
        default="all",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "prepare":
        prepare_all()
    elif args.mode == "run":
        run_all()
    elif args.mode == "summarize":
        summarize()
    elif args.mode == "all":
        run_all()
        summarize()


if __name__ == "__main__":
    main()
