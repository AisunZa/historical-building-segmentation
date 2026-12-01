from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# FINAL 100-EPOCH CONVERGENCE CHECK
# =============================================================================
#
# Purpose:
#   Decide whether the selected V6 protocol is still materially improving near
#   the 100-epoch budget, using SOURCE-VALIDATION HISTORY ONLY.
#
# This script does NOT use target-year results for the decision.
#
# Put this file in:
#   C:\Users\Surface\Desktop\lessons\1goal\article\first
#
# Expected result folders:
#   cross_epoch_final_multiseed100/
#       source1961_seed42/
#       source1961_seed123/
#       source1961_seed2026/
#       source1978_seed42/
#       ...
#       source1990_seed2026/
#
# Run:
#   python check_final100_convergence.py
#
# Outputs:
#   convergence_check_100/
#       convergence_by_run.csv
#       convergence_by_source.csv
#       convergence_report.txt
#       source1961_seed42_curve.png
#       ...
#
# Decision rule:
#   Compare the best SOURCE EMA Combined score in epochs 81-90 against 91-100.
#   A run is marked "materially_still_improving" when:
#
#       best(91-100) - best(81-90) > 0.0025
#
#   AND the late-window behavior is consistent with continued improvement:
#       - selected/best epoch is in 96-100, OR
#       - linear slope over epochs 91-100 is positive.
#
#   Overall:
#       if >= 3 of 9 runs are materially still improving -> consider extending
#       ALL runs uniformly to 125 epochs.
#       otherwise -> 100 epochs is considered adequate.
#
# Threshold 0.0025 was chosen before inspecting target performance and is in the
# previously discussed 0.002-0.003 range.
# =============================================================================


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / "cross_epoch_final_multiseed100"
OUTPUT_DIR = ROOT / "convergence_check_100"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = (1961, 1978, 1990)
SEEDS = (42, 123, 2026)

PREV_WINDOW = (81, 90)
LATE_WINDOW = (91, 100)

MATERIAL_IMPROVEMENT = 0.0025
BOUNDARY_START = 96
MIN_RUNS_FOR_EXTENSION = 3


# =============================================================================
# HISTORY COLUMN DETECTION
# =============================================================================

def detect_epoch_column(df: pd.DataFrame) -> str:
    candidates = ["epoch", "Epoch", "EPOCH"]
    for col in candidates:
        if col in df.columns:
            return col

    for col in df.columns:
        if str(col).strip().lower() == "epoch":
            return col

    raise RuntimeError(
        "Could not find an epoch column in training_history.csv. "
        f"Columns are: {list(df.columns)}"
    )


def detect_source_ema_combined_column(df: pd.DataFrame) -> str:
    """
    Find the SOURCE-validation EMA Combined metric without using target metrics.
    """
    cols = list(df.columns)

    # Most likely exact names first.
    exact_candidates = [
        "source_ema_combined",
        "val_ema_combined",
        "ema_combined",
        "source_val_ema_combined",
        "source_validation_ema_combined",
        "val_combined_ema",
        "combined_ema",
    ]
    for col in exact_candidates:
        if col in cols:
            return col

    # Flexible normalized matching.
    normalized: Dict[str, str] = {}
    for col in cols:
        key = (
            str(col)
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )
        normalized[key] = col

    # Prefer fields containing both EMA and combined, and source/val if present.
    ema_combined = []
    for key, original in normalized.items():
        if "ema" in key and "combined" in key:
            score = 0
            if "source" in key:
                score += 3
            if "val" in key or "valid" in key:
                score += 2
            if "target" in key:
                score -= 10
            ema_combined.append((score, original))

    if ema_combined:
        ema_combined.sort(key=lambda x: x[0], reverse=True)
        best_score, best_col = ema_combined[0]
        if best_score >= 0:
            return best_col

    raise RuntimeError(
        "Could not identify the SOURCE EMA Combined metric column.\n"
        f"Available columns:\n{cols}\n\n"
        "Open one training_history.csv and inspect its header. "
        "If necessary, add its column name to exact_candidates in this script."
    )


# =============================================================================
# RUN-LEVEL ANALYSIS
# =============================================================================

def run_folder(source: int, seed: int) -> Path:
    return RESULT_ROOT / f"source{source}_seed{seed}"


def subset_window(
    df: pd.DataFrame,
    epoch_col: str,
    metric_col: str,
    start: int,
    end: int,
) -> pd.DataFrame:
    out = df[[epoch_col, metric_col]].copy()
    out[epoch_col] = pd.to_numeric(out[epoch_col], errors="coerce")
    out[metric_col] = pd.to_numeric(out[metric_col], errors="coerce")
    out = out.dropna()
    return out[
        (out[epoch_col] >= start)
        & (out[epoch_col] <= end)
    ].copy()


def linear_slope(window_df: pd.DataFrame, epoch_col: str, metric_col: str) -> float:
    if len(window_df) < 2:
        return float("nan")

    x = window_df[epoch_col].to_numpy(dtype=float)
    y = window_df[metric_col].to_numpy(dtype=float)

    if np.allclose(x, x[0]):
        return float("nan")

    slope = np.polyfit(x, y, 1)[0]
    return float(slope)


def analyze_run(source: int, seed: int) -> dict:
    folder = run_folder(source, seed)
    history_path = folder / "training_history.csv"

    if not history_path.exists():
        return {
            "source_year": source,
            "seed": seed,
            "status": "missing_history",
        }

    df = pd.read_csv(history_path)
    epoch_col = detect_epoch_column(df)
    metric_col = detect_source_ema_combined_column(df)

    df = df.copy()
    df[epoch_col] = pd.to_numeric(df[epoch_col], errors="coerce")
    df[metric_col] = pd.to_numeric(df[metric_col], errors="coerce")
    df = df.dropna(subset=[epoch_col, metric_col]).sort_values(epoch_col)

    max_epoch = int(df[epoch_col].max())

    prev = subset_window(
        df, epoch_col, metric_col, PREV_WINDOW[0], PREV_WINDOW[1]
    )
    late = subset_window(
        df, epoch_col, metric_col, LATE_WINDOW[0], LATE_WINDOW[1]
    )

    if prev.empty or late.empty:
        return {
            "source_year": source,
            "seed": seed,
            "status": "insufficient_window_data",
            "metric_column": metric_col,
            "max_epoch": max_epoch,
        }

    prev_best_idx = prev[metric_col].idxmax()
    late_best_idx = late[metric_col].idxmax()
    global_best_idx = df[metric_col].idxmax()

    prev_best = float(prev.loc[prev_best_idx, metric_col])
    prev_best_epoch = int(prev.loc[prev_best_idx, epoch_col])

    late_best = float(late.loc[late_best_idx, metric_col])
    late_best_epoch = int(late.loc[late_best_idx, epoch_col])

    global_best = float(df.loc[global_best_idx, metric_col])
    global_best_epoch = int(df.loc[global_best_idx, epoch_col])

    delta = late_best - prev_best
    slope_late = linear_slope(late, epoch_col, metric_col)

    boundary_best = global_best_epoch >= BOUNDARY_START
    positive_late_slope = (
        np.isfinite(slope_late) and slope_late > 0.0
    )

    materially_still_improving = (
        delta > MATERIAL_IMPROVEMENT
        and (boundary_best or positive_late_slope)
    )

    # Extra descriptive diagnostics.
    first_late = float(late.iloc[0][metric_col])
    last_late = float(late.iloc[-1][metric_col])
    endpoint_change = last_late - first_late

    # Plot only SOURCE-validation metric.
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(
        df[epoch_col],
        df[metric_col],
        linewidth=1.5,
    )
    ax.axvline(PREV_WINDOW[0], linestyle="--", linewidth=1.0)
    ax.axvline(PREV_WINDOW[1], linestyle="--", linewidth=1.0)
    ax.axvline(LATE_WINDOW[0], linestyle="--", linewidth=1.0)
    ax.axvline(LATE_WINDOW[1], linestyle="--", linewidth=1.0)
    ax.scatter(
        [global_best_epoch],
        [global_best],
        s=45,
        zorder=3,
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Source-validation EMA Combined")
    ax.set_title(
        f"Source {source}, seed {seed} — convergence check"
    )
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / f"source{source}_seed{seed}_curve.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    return {
        "source_year": source,
        "seed": seed,
        "status": "ok",
        "metric_column": metric_col,
        "max_epoch": max_epoch,
        "prev_window_start": PREV_WINDOW[0],
        "prev_window_end": PREV_WINDOW[1],
        "prev_best": prev_best,
        "prev_best_epoch": prev_best_epoch,
        "late_window_start": LATE_WINDOW[0],
        "late_window_end": LATE_WINDOW[1],
        "late_best": late_best,
        "late_best_epoch": late_best_epoch,
        "late_minus_prev_best": delta,
        "late_slope_per_epoch": slope_late,
        "late_endpoint_change": endpoint_change,
        "global_best": global_best,
        "global_best_epoch": global_best_epoch,
        "best_in_epochs_96_100": boundary_best,
        "positive_late_slope": positive_late_slope,
        "materially_still_improving": materially_still_improving,
    }


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    rows: List[dict] = []

    for source in SOURCES:
        for seed in SEEDS:
            rows.append(analyze_run(source, seed))

    by_run = pd.DataFrame(rows)
    by_run.to_csv(
        OUTPUT_DIR / "convergence_by_run.csv",
        index=False,
    )

    ok = by_run[by_run["status"] == "ok"].copy()

    if ok.empty:
        raise RuntimeError(
            "No analyzable training histories were found."
        )

    by_source = (
        ok.groupby("source_year", as_index=False)
        .agg(
            n_runs=("seed", "count"),
            n_materially_improving=("materially_still_improving", "sum"),
            mean_late_minus_prev=("late_minus_prev_best", "mean"),
            max_late_minus_prev=("late_minus_prev_best", "max"),
            mean_late_slope=("late_slope_per_epoch", "mean"),
            latest_global_best_epoch=("global_best_epoch", "max"),
        )
        .sort_values("source_year")
    )

    by_source.to_csv(
        OUTPUT_DIR / "convergence_by_source.csv",
        index=False,
    )

    n_ok = len(ok)
    n_improving = int(ok["materially_still_improving"].sum())
    n_boundary = int(ok["best_in_epochs_96_100"].sum())

    if n_ok == 9 and n_improving >= MIN_RUNS_FOR_EXTENSION:
        overall_decision = "EXTEND_TO_125"
        decision_text = (
            f"{n_improving}/9 runs show material source-validation improvement "
            f"from epochs 81-90 to 91-100. Extend ALL 9 runs uniformly to "
            f"125 epochs."
        )
    elif n_ok == 9:
        overall_decision = "STOP_AT_100"
        decision_text = (
            f"Only {n_improving}/9 runs show material late source-validation "
            f"improvement. Treat 100 epochs as adequate and freeze the models "
            f"for the independent common-area test."
        )
    else:
        overall_decision = "INCOMPLETE"
        decision_text = (
            f"Only {n_ok}/9 histories were analyzable. Fix the missing histories "
            f"before making the epoch-budget decision."
        )

    report: List[str] = []
    report.append("=" * 92)
    report.append("FINAL 100-EPOCH SOURCE-VALIDATION CONVERGENCE CHECK")
    report.append("=" * 92)
    report.append("")
    report.append(
        "Decision uses SOURCE-validation EMA Combined history only. "
        "Target-year performance is not used."
    )
    report.append(
        f"Previous window: epochs {PREV_WINDOW[0]}-{PREV_WINDOW[1]}"
    )
    report.append(
        f"Late window: epochs {LATE_WINDOW[0]}-{LATE_WINDOW[1]}"
    )
    report.append(
        f"Material improvement threshold: > {MATERIAL_IMPROVEMENT:.4f}"
    )
    report.append("")

    report.append("RUN-LEVEL DIAGNOSTICS")
    report.append("-" * 92)

    for _, r in ok.sort_values(["source_year", "seed"]).iterrows():
        report.append(
            f"source={int(r.source_year)}, seed={int(r.seed)}: "
            f"best81-90={r.prev_best:.6f} (ep{int(r.prev_best_epoch)}), "
            f"best91-100={r.late_best:.6f} (ep{int(r.late_best_epoch)}), "
            f"delta={r.late_minus_prev_best:+.6f}, "
            f"late_slope={r.late_slope_per_epoch:+.6f}/epoch, "
            f"global_best_ep={int(r.global_best_epoch)}, "
            f"materially_improving={bool(r.materially_still_improving)}"
        )

    report.append("")
    report.append("SOURCE-LEVEL SUMMARY")
    report.append("-" * 92)

    for _, r in by_source.iterrows():
        report.append(
            f"{int(r.source_year)}: "
            f"{int(r.n_materially_improving)}/{int(r.n_runs)} runs materially improving; "
            f"mean late-vs-prev delta={r.mean_late_minus_prev:+.6f}; "
            f"max delta={r.max_late_minus_prev:+.6f}; "
            f"latest global-best epoch={int(r.latest_global_best_epoch)}"
        )

    report.append("")
    report.append("OVERALL")
    report.append("-" * 92)
    report.append(f"Best checkpoint in epochs 96-100: {n_boundary}/{n_ok}")
    report.append(f"Materially still improving: {n_improving}/{n_ok}")
    report.append(f"Decision: {overall_decision}")
    report.append(decision_text)
    report.append("")
    report.append(
        "Scientific note: this diagnostic should determine the epoch budget "
        "before the independent common-area test is examined."
    )

    report_path = OUTPUT_DIR / "convergence_report.txt"
    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n".join(report))
    print("\nSaved outputs to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
