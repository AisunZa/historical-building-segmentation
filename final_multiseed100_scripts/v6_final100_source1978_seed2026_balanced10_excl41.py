from __future__ import annotations

import json
import os
import random
import sys
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


# ============================================================================
# EARLY PROJ/GDAL ENVIRONMENT REPAIR (must run before GeoPandas/Rasterio import)
# ============================================================================

def _configure_proj_environment() -> None:
    """
    Try to point PROJ_LIB / PROJ_DATA to the proj.db bundled with this Python
    environment. This removes the repeated 'Cannot find proj.db' warning on many
    mixed pip/conda Windows installations.

    If no bundled database is found, nothing is changed and normal library
    discovery still applies.
    """
    prefix = Path(sys.prefix)
    exe_dir = Path(sys.executable).resolve().parent
    candidates = [
        prefix / "Lib" / "site-packages" / "pyproj" / "proj_dir" / "share" / "proj",
        prefix / "Library" / "share" / "proj",
        prefix / "share" / "proj",
        exe_dir / "Lib" / "site-packages" / "pyproj" / "proj_dir" / "share" / "proj",
        exe_dir.parent / "Library" / "share" / "proj",
    ]

    for candidate in candidates:
        if (candidate / "proj.db").exists():
            os.environ["PROJ_LIB"] = str(candidate)
            os.environ["PROJ_DATA"] = str(candidate)
            return


_configure_proj_environment()

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import segmentation_models_pytorch as smp
from tqdm import tqdm


# ============================================================================
# 1. CONFIGURATION
# ============================================================================


@dataclass(frozen=True)
class Config:
    # Data
    data_dir: str = r"C:\Users\Surface\Desktop\lessons\1goal\article\first\masks"
    output_dir_name: str = "cross_epoch_final_multiseed100/source1978_seed2026"
    # Reuse the EXACT same train/validation split as the earlier run
    # so this is a clean ablation rather than a different experiment.
    reuse_split_from_dir_name: str = "experiments/training_results_stable_v3"

    # ------------------------------------------------------------------
    # STRICT SOURCE-ONLY CROSS-EPOCH PROTOCOL
    # ------------------------------------------------------------------
    source_year: int = 1978
    train_years: Tuple[int, ...] = (1978,)
    evaluation_years: Tuple[int, ...] = (1961, 1978, 1990)

    # Dataset-quality exclusion applied consistently to ALL roles.
    excluded_masks: Tuple[int, ...] = (41,)

    # BALANCED-SOURCE-SIZE CONTROL
    # Exactly 10 source-training masks are used for every source year.
    # Selection is deterministic and uses only mask IDs + this seed; no
    # validation or target performance is used to choose the subset.
    balanced_source_train_count: int = 10
    balanced_subset_seed: int = 42

    # Only SOURCE-YEAR validation controls LR/checkpoint selection.
    # Target years are evaluated ONCE after training using the selected
    # source-validation checkpoint.
    final_eval_base_split: str = "validation"

    # Target-image statistics must not define normalization. The robust
    # normalization range is estimated from SOURCE-TRAINING imagery only,
    # then frozen and applied unchanged to every epoch.
    use_frozen_source_normalization: bool = True
    normalization_percentile_low: float = 1.0
    normalization_percentile_high: float = 99.0
    normalization_max_pixels_per_image: int = 200000

    # Reproducibility
    seed: int = 2026
    validation_fraction: float = 0.20

    # GTX 1650 / 4 GB-safe starting point
    patch_size: int = 192
    batch_size: int = 1
    accumulation_steps: int = 4  # effective batch ~= 4 optimizer samples
    num_workers: int = 0         # safest on Windows + Rasterio/GeoPandas

    # Training
    # Final selected-model training budget for the multi-seed protocol.
    epochs: int = 100
    encoder_learning_rate: float = 3e-5
    decoder_learning_rate: float = 1e-4
    weight_decay: float = 1e-4

    # GTX 1650 stability: use full FP32 by default. AMP can be enabled later
    # only after a stable smoke test.
    use_amp_on_cuda: bool = False
    early_stopping_patience: int = 100
    gradient_clip_norm: float = 5.0

    # Sampling
    train_crops_per_image: int = 30
    positive_crop_probability: float = 0.80

    # Historical-image augmentation
    p_flip_h: float = 0.50
    p_flip_v: float = 0.50
    p_rotate_90: float = 0.50
    p_brightness_contrast: float = 0.40
    p_gamma: float = 0.30
    p_blur: float = 0.30
    p_noise: float = 0.30
    p_resolution_loss: float = 0.20

    # Boundary-aware training
    boundary_tolerance_px: int = 2
    boundary_weight: float = 0.25
    edge_sigma_px: float = 1.5
    edge_loss_weight: float = 0.35

    # Evaluation
    threshold: float = 0.50
    boundary_metric_tolerance_px: int = 2

    # Model
    encoder_name: str = "resnet50"
    imagenet_pretrained: bool = True
    decoder_attention_type: str = "scse"
    freeze_encoder_batchnorm: bool = True
    replace_decoder_batchnorm_with_groupnorm: bool = True
    groupnorm_max_groups: int = 8

    # Epoch-wise EMA: stored on CPU so the 4 GB GTX 1650 does not need a
    # second full model in VRAM. The EMA is updated once after each epoch.
    use_epoch_ema: bool = True
    ema_decay: float = 0.90
    combined_f1_weight: float = 0.60
    combined_boundary_weight: float = 0.40
    validate_raw_and_ema: bool = True

    # Safety / resume
    strict_crs_check: bool = True
    # Some legacy shapefiles are missing their .prj metadata even though their
    # coordinates are known to be WGS84. Assign (do not reproject) this CRS when missing.
    missing_shapefile_crs: str = "EPSG:4326"
    resume_if_available: bool = True
    max_cached_samples: int = 4


CFG = Config()


# ============================================================================
# 2. PATHS / REPRODUCIBILITY
# ============================================================================


def get_paths(cfg: Config) -> Dict[str, Path]:
    data_dir = Path(cfg.data_dir)
    out_dir = data_dir.parent / cfg.output_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "data_dir": data_dir,
        "out_dir": out_dir,
        "split_csv": out_dir / "data_split.csv",
        "preflight_csv": out_dir / "data_preflight.csv",
        "history_csv": out_dir / "training_history.csv",
        "year_metrics_csv": out_dir / "validation_by_year.csv",
        "mask_metrics_csv": out_dir / "validation_by_mask.csv",
        "config_json": out_dir / "run_config.json",
        "protocol_info_json": out_dir / "protocol_info.json",
        "source_normalization_json": out_dir / "source_normalization.json",
        "normalization_diagnostics_csv": out_dir / "normalization_diagnostics.csv",
        "cross_epoch_by_year_csv": out_dir / "cross_epoch_final_by_year.csv",
        "cross_epoch_by_mask_csv": out_dir / "cross_epoch_final_by_mask.csv",
        "cross_epoch_summary_json": out_dir / "cross_epoch_final_summary.json",
        "last_checkpoint": out_dir / "last_checkpoint.pt",
        "best_raw_f1_model": out_dir / "best_raw_f1_model.pt",
        "best_ema_f1_model": out_dir / "best_ema_f1_model.pt",
        "best_ema_boundary_model": out_dir / "best_ema_boundary_model.pt",
        "best_ema_combined_model": out_dir / "best_ema_combined_model.pt",
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _as_cpu_byte_tensor(value) -> torch.Tensor:
    """Return RNG state in the exact format PyTorch expects.

    Checkpoints may be loaded on a CUDA device, which can move the saved CPU RNG
    tensor to CUDA. torch.set_rng_state() requires a CPU ByteTensor, so always
    normalize it here.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    return torch.as_tensor(value, dtype=torch.uint8, device="cpu").contiguous()


def restore_rng_state(state: dict) -> None:
    if not state:
        return

    # Python / NumPy states are ordinary Python objects.
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])

    # PyTorch CPU RNG state MUST be a CPU ByteTensor.
    if "torch_cpu" in state:
        torch.set_rng_state(_as_cpu_byte_tensor(state["torch_cpu"]))

    # CUDA RNG states are also serialized as byte tensors. Normalize them to
    # CPU ByteTensors first; torch.cuda.set_rng_state_all() copies them to the
    # corresponding CUDA generators internally.
    if torch.cuda.is_available() and "torch_cuda" in state:
        cuda_states = [_as_cpu_byte_tensor(x) for x in state["torch_cuda"]]
        if cuda_states:
            # Restore only the GPUs that currently exist. This also makes a
            # checkpoint robust if the machine's visible-GPU count changes.
            n = min(len(cuda_states), torch.cuda.device_count())
            for device_index in range(n):
                torch.cuda.set_rng_state(cuda_states[device_index], device=device_index)


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def atomic_torch_save(obj: dict, path: Path) -> None:
    """Write checkpoint atomically so a power loss is less likely to corrupt it."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


# ============================================================================
# 3. DATA DISCOVERY / YEAR MAPPING
# ============================================================================


def get_year(mask_number: int) -> int:
    """
    Corrected acquisition-year mapping supplied by the dataset author.

    1961: mask1-mask7, mask10-mask11, mask14, mask16-mask22
    1978: mask8-mask9, mask12-mask13, mask15, mask23-mask31
    1990: mask32-mask44
    """
    if (
        1 <= mask_number <= 7
        or mask_number in {10, 11, 14}
        or 16 <= mask_number <= 22
    ):
        return 1961

    if (
        mask_number in {8, 9, 12, 13, 15}
        or 23 <= mask_number <= 31
    ):
        return 1978

    if 32 <= mask_number <= 44:
        return 1990

    raise ValueError(f"Unexpected mask number: {mask_number}")


def find_samples(data_dir: Path, train_years: Sequence[int]) -> List[dict]:
    samples: List[dict] = []

    for number in range(1, 45):
        year = get_year(number)
        if year not in train_years:
            continue

        tif = data_dir / f"mask{number}.tif"
        shp = data_dir / f"mask{number}.shp"

        missing = []
        if not tif.exists():
            missing.append(str(tif))
        if not shp.exists():
            missing.append(str(shp))
        if missing:
            raise FileNotFoundError(
                "Missing required training file(s):\n" + "\n".join(missing)
            )

        samples.append({"id": number, "year": year, "tif": tif, "shp": shp})

    if not samples:
        raise RuntimeError(f"No training samples found in {data_dir}")

    return samples


# ============================================================================
# 4. DATA INTEGRITY / PREFLIGHT
# ============================================================================


def _repair_geometries(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf[gdf.geometry.notnull()].copy()
    if len(gdf) == 0:
        return gdf

    invalid = ~gdf.geometry.is_valid
    if invalid.any():
        # buffer(0) is widely compatible across Shapely versions for polygon repair.
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].buffer(0)
        gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()
    return gdf


def preflight_samples(samples: Sequence[dict], cfg: Config, csv_path: Path) -> None:
    rows = []
    fatal_errors = []

    print("\nRunning data preflight checks...")

    for sample in tqdm(samples, desc="Preflight"):
        with rasterio.open(sample["tif"]) as src:
            raster_crs = src.crs
            width = src.width
            height = src.height
            bands = src.count
            dtype = str(src.dtypes[0]) if src.count else "unknown"
            px_x = abs(float(src.transform.a))
            px_y = abs(float(src.transform.e))
            bounds = src.bounds

        try:
            gdf = gpd.read_file(sample["shp"])
        except Exception as exc:
            fatal_errors.append(f"mask{sample['id']}: cannot read shapefile: {exc}")
            continue

        original_count = len(gdf)
        invalid_count = int((~gdf.geometry.is_valid).sum()) if original_count else 0
        gdf = _repair_geometries(gdf)

        # Legacy shapefiles can have correct WGS84 coordinates but no .prj file.
        # In that case we ASSIGN the known CRS; we do not transform coordinates.
        if gdf.crs is None and cfg.missing_shapefile_crs:
            gdf = gdf.set_crs(cfg.missing_shapefile_crs, allow_override=True)
            print(
                f"\n  mask{sample['id']}: missing shapefile CRS metadata -> "
                f"assuming {cfg.missing_shapefile_crs}"
            )

        shp_crs = gdf.crs

        if width <= 0 or height <= 0 or bands <= 0:
            fatal_errors.append(f"mask{sample['id']}: invalid raster dimensions/bands")

        if cfg.strict_crs_check:
            if raster_crs is None:
                fatal_errors.append(f"mask{sample['id']}: raster has no CRS")
            if shp_crs is None:
                fatal_errors.append(f"mask{sample['id']}: shapefile has no CRS")

        overlap_ok = None
        if len(gdf) > 0 and raster_crs is not None and shp_crs is not None:
            try:
                if gdf.crs != raster_crs:
                    gdf = gdf.to_crs(raster_crs)
                minx, miny, maxx, maxy = gdf.total_bounds
                overlap_ok = not (
                    maxx < bounds.left
                    or minx > bounds.right
                    or maxy < bounds.bottom
                    or miny > bounds.top
                )
                if not overlap_ok:
                    fatal_errors.append(
                        f"mask{sample['id']}: polygon bounds do not overlap raster bounds"
                    )
            except Exception as exc:
                fatal_errors.append(
                    f"mask{sample['id']}: CRS/overlap check failed: {exc}"
                )

        rows.append(
            {
                "mask": sample["id"],
                "year": sample["year"],
                "width_px": width,
                "height_px": height,
                "bands": bands,
                "dtype": dtype,
                "pixel_size_x": px_x,
                "pixel_size_y": px_y,
                "raster_crs": str(raster_crs),
                "shapefile_crs": str(shp_crs),
                "polygon_count_original": original_count,
                "invalid_geometry_count": invalid_count,
                "polygon_raster_overlap": overlap_ok,
            }
        )

    pd.DataFrame(rows).to_csv(csv_path, index=False)

    if fatal_errors:
        print("\nDATA PREFLIGHT FAILED. Fix these before training:\n")
        for err in fatal_errors:
            print(" -", err)
        raise RuntimeError("Data preflight failed; training was not started.")

    print(f"Data preflight passed. Report saved to: {csv_path}")


# ============================================================================
# 5. REPRODUCIBLE WHOLE-MASK TRAIN / VALIDATION SPLIT
# ============================================================================


def create_split(samples: Sequence[dict], cfg: Config) -> Tuple[List[dict], List[dict]]:
    rng = np.random.default_rng(cfg.seed)
    train, val = [], []

    for year in sorted(set(s["year"] for s in samples)):
        year_samples = [dict(s) for s in samples if s["year"] == year]
        rng.shuffle(year_samples)
        n_val = max(1, int(round(len(year_samples) * cfg.validation_fraction)))
        val.extend(year_samples[:n_val])
        train.extend(year_samples[n_val:])

    return train, val


def get_or_create_split(
    samples: Sequence[dict], cfg: Config, split_csv: Path
) -> Tuple[List[dict], List[dict]]:
    by_id = {s["id"]: s for s in samples}

    if split_csv.exists():
        df = pd.read_csv(split_csv)
        selected_ids = set(by_id)
        csv_ids = set(int(x) for x in df["mask"].tolist())
        if selected_ids == csv_ids:
            train_ids = [int(x) for x in df.loc[df["split"] == "train", "mask"]]
            val_ids = [int(x) for x in df.loc[df["split"] == "validation", "mask"]]
            print(f"\nReusing existing split: {split_csv}")
            return [by_id[i] for i in train_ids], [by_id[i] for i in val_ids]
        else:
            raise RuntimeError(
                "Existing data_split.csv does not match the currently selected TRAIN_YEARS. "
                "Use a new output_dir_name for a different experiment, or remove the old split CSV."
            )

    # For this ablation, prefer the exact split from the earlier v3/v5 run.
    source_split = Path(cfg.data_dir).parent / cfg.reuse_split_from_dir_name / "data_split.csv"
    if source_split.exists():
        df = pd.read_csv(source_split)
        selected_ids = set(by_id)
        csv_ids = set(int(x) for x in df["mask"].tolist())
        if selected_ids == csv_ids:
            train_ids = [int(x) for x in df.loc[df["split"] == "train", "mask"]]
            val_ids = [int(x) for x in df.loc[df["split"] == "validation", "mask"]]
            rows = []
            for i in train_ids:
                rows.append({"mask": i, "year": by_id[i]["year"], "split": "train"})
            for i in val_ids:
                rows.append({"mask": i, "year": by_id[i]["year"], "split": "validation"})
            pd.DataFrame(rows).to_csv(split_csv, index=False)
            print(f"\nCopied exact comparison split from: {source_split}")
            return [by_id[i] for i in train_ids], [by_id[i] for i in val_ids]

    train, val = create_split(samples, cfg)

    rows = []
    for s in train:
        rows.append({"mask": s["id"], "year": s["year"], "split": "train"})
    for s in val:
        rows.append({"mask": s["id"], "year": s["year"], "split": "validation"})
    pd.DataFrame(rows).to_csv(split_csv, index=False)
    print(f"\nSaved reproducible split to: {split_csv}")
    return train, val


def build_source_only_protocol(
    all_samples: Sequence[dict],
    cfg: Config,
    protocol_csv: Path,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """
    Strict source-only protocol using the SAME fixed article train/validation
    MASK IDs, while recomputing acquisition year from the corrected get_year().

    IMPORTANT:
      * The old data_split.csv 'year' column is NOT trusted for filtering.
      * Only its mask IDs and train/validation membership are reused.
      * Every mask year is recomputed from get_year(mask_id).

    Training:
        corrected SOURCE-year masks in the fixed base TRAIN split

    Model selection:
        corrected SOURCE-year masks in the fixed base VALIDATION split

    Final cross-epoch evaluation:
        all fixed base VALIDATION masks from 1961 / 1978 / 1990
    """
    by_id = {int(s["id"]): s for s in all_samples}

    source_split = (
        Path(cfg.data_dir).parent
        / cfg.reuse_split_from_dir_name
        / "data_split.csv"
    )
    if not source_split.exists():
        raise FileNotFoundError(
            "Could not find the fixed article split:\n"
            f"{source_split}"
        )

    df = pd.read_csv(source_split).copy()
    required = {"mask", "split"}
    if not required.issubset(df.columns):
        raise RuntimeError(
            f"{source_split} must contain columns {sorted(required)}"
        )

    df["mask"] = df["mask"].astype(int)
    df["split"] = df["split"].astype(str).str.lower()

    # Retain the obsolete year only as an audit field.
    if "year" in df.columns:
        df["year_from_old_split_csv"] = pd.to_numeric(
            df["year"], errors="coerce"
        )
    else:
        df["year_from_old_split_csv"] = np.nan

    # AUTHORITATIVE corrected year used by all protocol decisions.
    df["year"] = df["mask"].map(get_year).astype(int)

    excluded_set = {int(x) for x in cfg.excluded_masks}

    # Excluded masks may still exist in the historical split CSV. That is OK:
    # they are intentionally absent from by_id after main() filters them out.
    missing = sorted(
        (set(df["mask"]) - set(by_id)) - excluded_set
    )
    if missing:
        raise RuntimeError(
            f"Fixed split references masks not discovered in data_dir: {missing}"
        )

    source_train_ids = df.loc[
        (~df["mask"].isin(excluded_set))
        & (df["year"] == int(cfg.source_year))
        & (df["split"] == "train"),
        "mask",
    ].tolist()

    source_val_ids = df.loc[
        (~df["mask"].isin(excluded_set))
        & (df["year"] == int(cfg.source_year))
        & (df["split"] == "validation"),
        "mask",
    ].tolist()

    final_eval_ids = df.loc[
        (~df["mask"].isin(excluded_set))
        & (df["year"].isin([int(y) for y in cfg.evaluation_years]))
        & (df["split"] == str(cfg.final_eval_base_split).lower()),
        "mask",
    ].tolist()

    if not source_train_ids:
        raise RuntimeError(f"No source-training masks found for {cfg.source_year}.")
    if not source_val_ids:
        raise RuntimeError(f"No source-validation masks found for {cfg.source_year}.")
    if not final_eval_ids:
        raise RuntimeError("No final cross-epoch evaluation masks were found.")

    # --------------------------------------------------------------
    # BALANCED-SOURCE-SIZE CONTROL
    # --------------------------------------------------------------
    available_source_train_ids = [int(i) for i in source_train_ids]
    target_count = int(cfg.balanced_source_train_count)
    if target_count <= 0:
        raise ValueError("balanced_source_train_count must be > 0.")
    if len(available_source_train_ids) < target_count:
        raise RuntimeError(
            f"Source year {cfg.source_year} has only "
            f"{len(available_source_train_ids)} training masks, but "
            f"balanced_source_train_count={target_count}."
        )

    if len(available_source_train_ids) > target_count:
        rng = np.random.default_rng(
            int(cfg.balanced_subset_seed) + int(cfg.source_year)
        )
        chosen = rng.choice(
            np.asarray(available_source_train_ids, dtype=np.int64),
            size=target_count,
            replace=False,
        )
        chosen_set = {int(x) for x in chosen.tolist()}
        # Preserve the original fixed-split ordering after selection.
        source_train_ids = [
            int(i) for i in available_source_train_ids
            if int(i) in chosen_set
        ]
    else:
        source_train_ids = list(available_source_train_ids)

    balanced_omitted_ids = [
        int(i) for i in available_source_train_ids
        if int(i) not in set(source_train_ids)
    ]

    source_train = [by_id[int(i)] for i in source_train_ids]
    source_val = [by_id[int(i)] for i in source_val_ids]
    final_eval = [by_id[int(i)] for i in final_eval_ids]

    # Reproducibility/audit table written into the NEW experiment directory.
    rows = []
    source_train_set = set(int(i) for i in source_train_ids)
    source_val_set = set(int(i) for i in source_val_ids)
    final_eval_set = set(int(i) for i in final_eval_ids)

    for _, r in df.sort_values(["year", "mask"]).iterrows():
        mask_id = int(r["mask"])
        corrected_year = int(r["year"])

        if mask_id in excluded_set:
            role = "excluded_dataset_quality"
        elif (
            corrected_year == int(cfg.source_year)
            and str(r["split"]) == "train"
            and mask_id in set(balanced_omitted_ids)
        ):
            role = "source_train_omitted_for_balance"
        elif mask_id in source_train_set:
            role = "source_train_balanced"
        elif mask_id in source_val_set:
            role = "source_validation_and_final_eval"
        elif mask_id in final_eval_set:
            role = "target_holdout_final_eval"
        else:
            role = "unused_in_source1978_balanced10_protocol"

        old_year = r["year_from_old_split_csv"]
        old_year_value = None if pd.isna(old_year) else int(old_year)

        rows.append(
            {
                "mask": mask_id,
                "year": corrected_year,
                "year_from_old_split_csv": old_year_value,
                "year_was_corrected": (
                    old_year_value is not None
                    and old_year_value != corrected_year
                ),
                "excluded": mask_id in excluded_set,
                "balanced_source_selected": mask_id in source_train_set,
                "balanced_source_omitted": mask_id in set(balanced_omitted_ids),
                "base_split": str(r["split"]),
                "protocol_role": role,
            }
        )

    pd.DataFrame(rows).to_csv(protocol_csv, index=False)

    print("\nCorrected year mapping is ACTIVE.")
    print("Old data_split.csv year values are ignored for protocol selection.")
    print(
        f"Balanced source control: selected {len(source_train_ids)}/"
        f"{len(available_source_train_ids)} source-train masks "
        f"(seed={cfg.balanced_subset_seed})."
    )
    print("Balanced source TRAIN IDs:", source_train_ids)
    print("Omitted only for balancing:", balanced_omitted_ids)

    return source_train, source_val, final_eval


# ============================================================================
# 6. RASTER / VECTOR READING
# ============================================================================


SOURCE_NORMALIZATION_STATS: Dict[str, float] | None = None


def _read_grayscale_raw(
    src: rasterio.io.DatasetReader,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read grayscale radiometry without target-dependent normalization."""
    data = src.read().astype(np.float32)

    if data.shape[0] >= 3:
        image = 0.299 * data[0] + 0.587 * data[1] + 0.114 * data[2]
    else:
        image = data[0]

    valid = (src.dataset_mask() > 0) & np.isfinite(image)
    if not valid.any():
        raise RuntimeError(f"Raster has no valid pixels: {src.name}")

    return image.astype(np.float32), valid


def set_source_normalization(stats: dict) -> None:
    global SOURCE_NORMALIZATION_STATS
    low = float(stats["low"])
    high = float(stats["high"])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError(f"Invalid frozen source normalization range: {stats}")
    SOURCE_NORMALIZATION_STATS = dict(stats)


def estimate_or_load_source_normalization(
    source_train_samples: Sequence[dict],
    cfg: Config,
    json_path: Path,
) -> dict:
    """
    Estimate the robust intensity range from SOURCE-TRAINING imagery only.

    A fixed, seeded subsample prevents very large orthophotos from exhausting
    memory. No target-year pixels participate in these statistics.
    """
    expected_ids = [int(s["id"]) for s in source_train_samples]

    if json_path.exists():
        stats = json.loads(json_path.read_text(encoding="utf-8"))
        if int(stats.get("source_year", -1)) != int(cfg.source_year):
            raise RuntimeError(
                "Existing source_normalization.json belongs to another source year."
            )
        if [int(x) for x in stats.get("source_train_ids", [])] != expected_ids:
            raise RuntimeError(
                "Existing source_normalization.json was estimated from a different "
                "source-training set. Use a new output folder."
            )
        set_source_normalization(stats)
        print(f"Reusing frozen SOURCE normalization: {json_path}")
        return stats

    sampled_values = []

    for sample in tqdm(source_train_samples, desc="Source normalization"):
        with rasterio.open(sample["tif"]) as src:
            image, valid = _read_grayscale_raw(src)

        values = image[valid]
        max_n = max(1000, int(cfg.normalization_max_pixels_per_image))

        if values.size > max_n:
            rng = np.random.default_rng(cfg.seed + int(sample["id"]))
            idx = rng.choice(values.size, size=max_n, replace=False)
            values = values[idx]

        sampled_values.append(values.astype(np.float32, copy=False))

    pooled = np.concatenate(sampled_values)
    low = float(np.percentile(pooled, cfg.normalization_percentile_low))
    high = float(np.percentile(pooled, cfg.normalization_percentile_high))

    if high <= low:
        low = float(np.min(pooled))
        high = float(np.max(pooled))

    if high <= low:
        raise RuntimeError(
            "Source-training imagery has no usable radiometric range."
        )

    stats = {
        "source_year": int(cfg.source_year),
        "source_train_ids": expected_ids,
        "percentile_low": float(cfg.normalization_percentile_low),
        "percentile_high": float(cfg.normalization_percentile_high),
        "low": low,
        "high": high,
        "sampled_pixel_count": int(pooled.size),
        "target_statistics_used": False,
    }
    save_json(json_path, stats)
    set_source_normalization(stats)

    print(
        "Frozen SOURCE normalization estimated ONLY from "
        f"{cfg.source_year} training masks: low={low:.6g}, high={high:.6g}"
    )
    return stats


def read_grayscale_normalized(src: rasterio.io.DatasetReader) -> np.ndarray:
    """
    Strict source-only normalization.

    The low/high radiometric range is estimated once from SOURCE-TRAINING
    imagery and then frozen. The current image -- including target-year images
    -- never defines its own normalization statistics.
    """
    if SOURCE_NORMALIZATION_STATS is None:
        raise RuntimeError(
            "SOURCE_NORMALIZATION_STATS is not initialized. "
            "Call estimate_or_load_source_normalization() before loading samples."
        )

    image, valid = _read_grayscale_raw(src)

    low = float(SOURCE_NORMALIZATION_STATS["low"])
    high = float(SOURCE_NORMALIZATION_STATS["high"])

    image = np.clip((image - low) / (high - low), 0.0, 1.0)
    image[~valid] = 0.0

    return image.astype(np.float32)


def write_normalization_diagnostics(
    samples: Sequence[dict],
    stats: dict,
    csv_path: Path,
) -> None:
    """
    Quantify how each held-out image sits relative to the frozen source range.
    This is diagnostic only; it does not alter preprocessing or selection.
    """
    rows = []
    low = float(stats["low"])
    high = float(stats["high"])

    for sample in samples:
        with rasterio.open(sample["tif"]) as src:
            image, valid = _read_grayscale_raw(src)

        values = image[valid]
        rows.append(
            {
                "mask": int(sample["id"]),
                "year": int(sample["year"]),
                "valid_pixels": int(values.size),
                "raw_mean": float(values.mean()),
                "raw_std": float(values.std()),
                "fraction_below_source_low": float(np.mean(values < low)),
                "fraction_above_source_high": float(np.mean(values > high)),
                "source_low": low,
                "source_high": high,
            }
        )

    pd.DataFrame(rows).to_csv(csv_path, index=False)


def create_building_mask(shapefile: Path, raster: rasterio.io.DatasetReader) -> np.ndarray:
    buildings = gpd.read_file(shapefile)
    buildings = _repair_geometries(buildings)

    # Same rule as preflight: if the legacy shapefile is missing CRS metadata,
    # assign the known CRS without changing the coordinate values.
    if buildings.crs is None and CFG.missing_shapefile_crs:
        buildings = buildings.set_crs(CFG.missing_shapefile_crs, allow_override=True)

    if len(buildings) == 0:
        return np.zeros((raster.height, raster.width), dtype=np.uint8)

    if raster.crs is not None and buildings.crs is not None and buildings.crs != raster.crs:
        buildings = buildings.to_crs(raster.crs)

    geometry_values = [
        (geom, 1)
        for geom in buildings.geometry
        if geom is not None and not geom.is_empty
    ]

    return rasterize(
        geometry_values,
        out_shape=(raster.height, raster.width),
        transform=raster.transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    )


def load_full_sample(sample: dict) -> Tuple[np.ndarray, np.ndarray]:
    with rasterio.open(sample["tif"]) as src:
        image = read_grayscale_normalized(src)
        mask = create_building_mask(sample["shp"], src)
    return image, mask


# ============================================================================
# 7. PRETRAINED-ENCODER INPUT STANDARDIZATION
# ============================================================================


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def to_imagenet_3ch(image: np.ndarray) -> np.ndarray:
    """Replicate grayscale to RGB-like 3 channels and use ImageNet normalization."""
    image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    image = np.clip(image, 0.0, 1.0).astype(np.float32, copy=False)
    image_3ch = np.stack([image, image, image], axis=0).astype(np.float32, copy=False)
    image_3ch = (image_3ch - IMAGENET_MEAN) / IMAGENET_STD
    if not np.isfinite(image_3ch).all():
        raise RuntimeError("Non-finite values produced during ImageNet standardization.")
    return np.ascontiguousarray(image_3ch, dtype=np.float32)


# ============================================================================
# 8. BOUNDARY TARGETS / UNCERTAINTY HANDLING
# ============================================================================


def binary_boundary(mask: np.ndarray) -> np.ndarray:
    building = mask.astype(bool)
    dil = binary_dilation(building, iterations=1)
    ero = binary_erosion(building, iterations=1)
    return np.logical_xor(dil, ero)


def create_boundary_information(
    mask: np.ndarray, cfg: Config
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      soft_edge_target: smooth distance-to-boundary supervision in [0,1]
      segmentation_weights: lower weight near uncertain 1-2 px polygon boundary
    """
    boundary = binary_boundary(mask)

    if boundary.any():
        distance = distance_transform_edt(~boundary)
        sigma = max(float(cfg.edge_sigma_px), 1e-6)
        soft_edge = np.exp(-(distance ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    else:
        soft_edge = np.zeros(mask.shape, dtype=np.float32)

    uncertain = binary_dilation(
        boundary, iterations=max(1, int(cfg.boundary_tolerance_px))
    )
    seg_weights = np.ones(mask.shape, dtype=np.float32)
    seg_weights[uncertain] = float(cfg.boundary_weight)

    return soft_edge, seg_weights


# ============================================================================
# 8. TRAINING PATCH SAMPLING / AUGMENTATION
# ============================================================================


def pad_2d(arr: np.ndarray, target_size: int, mode: str, constant: float = 0) -> np.ndarray:
    h, w = arr.shape
    pad_h = max(0, target_size - h)
    pad_w = max(0, target_size - w)
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    if pad_h == 0 and pad_w == 0:
        return arr
    if mode == "constant":
        return np.pad(arr, ((top, bottom), (left, right)), mode=mode, constant_values=constant)
    return np.pad(arr, ((top, bottom), (left, right)), mode=mode)


def random_crop(image: np.ndarray, mask: np.ndarray, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    image = pad_2d(image, cfg.patch_size, mode="reflect")
    mask = pad_2d(mask, cfg.patch_size, mode="constant", constant=0)
    h, w = image.shape

    if mask.any() and random.random() < cfg.positive_crop_probability:
        ys, xs = np.where(mask == 1)
        idx = random.randrange(len(xs))
        cy, cx = int(ys[idx]), int(xs[idx])
        jitter = cfg.patch_size // 4
        cy += random.randint(-jitter, jitter)
        cx += random.randint(-jitter, jitter)
        y = int(np.clip(cy - cfg.patch_size // 2, 0, h - cfg.patch_size))
        x = int(np.clip(cx - cfg.patch_size // 2, 0, w - cfg.patch_size))
    else:
        y = random.randint(0, max(0, h - cfg.patch_size))
        x = random.randint(0, max(0, w - cfg.patch_size))

    return (
        image[y : y + cfg.patch_size, x : x + cfg.patch_size].copy(),
        mask[y : y + cfg.patch_size, x : x + cfg.patch_size].copy(),
    )


def historical_augmentation(
    image: np.ndarray, mask: np.ndarray, cfg: Config
) -> Tuple[np.ndarray, np.ndarray]:
    # Geometry (image and mask together)
    if random.random() < cfg.p_flip_h:
        image, mask = np.fliplr(image), np.fliplr(mask)
    if random.random() < cfg.p_flip_v:
        image, mask = np.flipud(image), np.flipud(mask)
    if random.random() < cfg.p_rotate_90:
        k = random.randint(1, 3)
        image, mask = np.rot90(image, k), np.rot90(mask, k)

    image = np.ascontiguousarray(image, dtype=np.float32)
    mask = np.ascontiguousarray(mask, dtype=np.uint8)

    # Radiometric / historical degradation
    if random.random() < cfg.p_brightness_contrast:
        contrast = random.uniform(0.80, 1.20)
        brightness = random.uniform(-0.10, 0.10)
        image = np.clip(contrast * image + brightness, 0.0, 1.0)

    if random.random() < cfg.p_gamma:
        gamma = random.uniform(0.80, 1.25)
        image = np.power(np.clip(image, 0.0, 1.0), gamma)

    if random.random() < cfg.p_blur:
        kernel = random.choice([3, 5])
        sigma = random.uniform(0.4, 1.3)
        image = cv2.GaussianBlur(image, (kernel, kernel), sigma)

    if random.random() < cfg.p_noise:
        sigma = random.uniform(0.005, 0.035)
        noise = np.random.normal(0.0, sigma, image.shape).astype(np.float32)
        image = np.clip(image + noise, 0.0, 1.0)

    if random.random() < cfg.p_resolution_loss:
        h, w = image.shape
        scale = random.uniform(0.65, 0.90)
        small = cv2.resize(
            image,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        image = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    return (
        np.ascontiguousarray(image, dtype=np.float32),
        np.ascontiguousarray(mask, dtype=np.uint8),
    )


class SampleCache:
    """Small LRU cache so RAM does not silently grow to hold every full raster."""

    def __init__(self, max_items: int):
        self.max_items = max(1, int(max_items))
        self.cache: OrderedDict[int, Tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def get(self, sample: dict) -> Tuple[np.ndarray, np.ndarray]:
        sid = int(sample["id"])
        if sid in self.cache:
            value = self.cache.pop(sid)
            self.cache[sid] = value
            return value

        value = load_full_sample(sample)
        self.cache[sid] = value
        while len(self.cache) > self.max_items:
            self.cache.popitem(last=False)
        return value


class TrainingDataset(Dataset):
    def __init__(self, samples: Sequence[dict], cfg: Config):
        self.samples = list(samples)
        self.cfg = cfg
        self.cache = SampleCache(cfg.max_cached_samples)
        self.sample_order = list(range(len(self.samples)))

    def set_epoch(self, epoch: int) -> None:
        # Shuffle WHOLE source areas each epoch while keeping that area's crops
        # contiguous. This avoids repeatedly reloading large rasters from disk.
        rng = random.Random(self.cfg.seed + epoch)
        self.sample_order = list(range(len(self.samples)))
        rng.shuffle(self.sample_order)

    def __len__(self) -> int:
        return len(self.samples) * self.cfg.train_crops_per_image

    def __getitem__(self, index: int):
        block = index // self.cfg.train_crops_per_image
        sample_index = self.sample_order[block]
        sample = self.samples[sample_index]
        image, mask = self.cache.get(sample)

        image, mask = random_crop(image, mask, self.cfg)
        image, mask = historical_augmentation(image, mask, self.cfg)
        edge, seg_weights = create_boundary_information(mask, self.cfg)

        # Thesis-style 3-channel grayscale + correct normalization for pretrained ResNet50.
        image_3ch = to_imagenet_3ch(image)

        if not np.isfinite(edge).all() or not np.isfinite(seg_weights).all():
            raise RuntimeError(f"mask{sample['id']}: non-finite edge/weight target")

        return (
            torch.from_numpy(image_3ch).float(),
            torch.from_numpy(mask[None].astype(np.float32)),
            torch.from_numpy(edge[None].astype(np.float32)),
            torch.from_numpy(seg_weights[None].astype(np.float32)),
            torch.tensor(int(sample["id"]), dtype=torch.int64),
        )


# ============================================================================
# 9. MODEL / NORMALIZATION STABILITY
# ============================================================================


def _best_group_count(channels: int, max_groups: int = 8) -> int:
    """Largest group count <= max_groups that divides channels."""
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _replace_batchnorm_with_groupnorm(module: nn.Module, max_groups: int = 8) -> None:
    """Recursively replace decoder BatchNorm2d layers with GroupNorm."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            groups = _best_group_count(child.num_features, max_groups)
            setattr(module, name, nn.GroupNorm(groups, child.num_features, affine=True))
        else:
            _replace_batchnorm_with_groupnorm(child, max_groups)


def _freeze_batchnorm_module(module: nn.Module) -> None:
    """
    Freeze BatchNorm RUNNING STATISTICS by keeping BN layers in eval mode.

    The affine gamma/beta parameters remain trainable. This lets the pretrained
    encoder adapt its channel scaling to historical grayscale imagery without
    estimating unstable batch statistics from batch size 1.
    """
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


class BoundaryRobustUNetPlusPlus(nn.Module):
    """
    Stability-focused article ablation:
      - U-Net++ + ImageNet-pretrained ResNet50
      - 3-channel replicated grayscale input
      - scSE decoder attention
      - decoder BatchNorm -> GroupNorm (safe for batch size 1)
      - encoder BatchNorm statistics frozen
      - building-mask head + soft-boundary head

    This deliberately DOES NOT add gated cross-attention or four-stream fusion yet.
    We first test whether normalization + EMA fixes validation instability.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        encoder_weights = "imagenet" if cfg.imagenet_pretrained else None

        self.network = smp.UnetPlusPlus(
            encoder_name=cfg.encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
            activation=None,
            decoder_channels=(256, 128, 64, 32, 16),
            decoder_attention_type=cfg.decoder_attention_type,
            decoder_interpolation="bilinear",
        )

        if cfg.replace_decoder_batchnorm_with_groupnorm:
            _replace_batchnorm_with_groupnorm(
                self.network.decoder, max_groups=cfg.groupnorm_max_groups
            )

        # Edge head uses GroupNorm directly. 16 channels -> normally 8 groups.
        edge_groups = _best_group_count(16, cfg.groupnorm_max_groups)
        self.edge_head = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(edge_groups, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )

        if cfg.freeze_encoder_batchnorm:
            _freeze_batchnorm_module(self.network.encoder)

    def train(self, mode: bool = True):
        # nn.Module.train() would normally put every BatchNorm layer back into
        # training mode. Re-freeze encoder BN after each call so batch-size-1
        # statistics never overwrite ImageNet running statistics.
        super().train(mode)
        if mode and self.cfg.freeze_encoder_batchnorm:
            _freeze_batchnorm_module(self.network.encoder)
        return self

    def forward(self, image: torch.Tensor):
        features = self.network.encoder(image)
        decoded = self.network.decoder(features)
        seg_logits = self.network.segmentation_head(decoded)
        edge_logits = self.edge_head(decoded)
        return seg_logits, edge_logits


def build_model(cfg: Config) -> BoundaryRobustUNetPlusPlus:
    try:
        return BoundaryRobustUNetPlusPlus(cfg)
    except Exception as exc:
        if cfg.imagenet_pretrained:
            raise RuntimeError(
                "Could not initialize/download ImageNet ResNet50 weights. "
                "Connect to the internet and rerun, or set imagenet_pretrained=False. "
                f"Original error: {exc}"
            ) from exc
        raise


# ----------------------------------------------------------------------------
# CPU epoch-wise EMA
# ----------------------------------------------------------------------------


class EpochEMA:
    """
    Exponential moving average of model state across completed epochs.

    The shadow state is stored on CPU to avoid consuming extra GTX 1650 VRAM.
    Floating tensors are EMA-averaged; integer/bool buffers are copied exactly.
    """

    def __init__(self, decay: float = 0.90):
        if not (0.0 <= decay < 1.0):
            raise ValueError("EMA decay must be in [0, 1).")
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {}
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        state = model.state_dict()
        if not self.shadow:
            self.shadow = {k: v.detach().cpu().clone() for k, v in state.items()}
            self.num_updates = 1
            return

        d = self.decay
        for key, value in state.items():
            current = value.detach().cpu()
            if key not in self.shadow:
                self.shadow[key] = current.clone()
            elif torch.is_floating_point(current):
                self.shadow[key].mul_(d).add_(current, alpha=1.0 - d)
            else:
                self.shadow[key].copy_(current)
        self.num_updates += 1

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: dict) -> None:
        if not state:
            return
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        self.shadow = {
            k: v.detach().cpu().clone()
            for k, v in state.get("shadow", {}).items()
        }

    def is_ready(self) -> bool:
        return bool(self.shadow)


@torch.no_grad()
def _cpu_model_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def _load_cpu_state_into_model(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict(state, strict=True)


# ============================================================================
# 10. LOSSES
# ============================================================================


def weighted_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    per_pixel = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (per_pixel * weights).sum() / weights.sum().clamp_min(1.0)


def weighted_soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * target * weights).sum(dim=dims)
    denominator = ((probs + target) * weights).sum(dim=dims)
    dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    return 1.0 - dice.mean()


def weighted_soft_dice_loss_general(
    logits: torch.Tensor, target: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * target * weights).sum(dim=dims)
    denominator = ((probs + target) * weights).sum(dim=dims)
    dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    return 1.0 - dice.mean()


def calculate_loss(
    seg_logits: torch.Tensor,
    edge_logits: torch.Tensor,
    mask: torch.Tensor,
    soft_edge: torch.Tensor,
    seg_weights: torch.Tensor,
    cfg: Config,
    valid_mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Compute losses in FP32 even if model inference later uses AMP. This is
    # substantially more numerically stable for BCE/Dice on small batches.
    seg_logits = seg_logits.float()
    edge_logits = edge_logits.float()
    mask = mask.float()
    soft_edge = soft_edge.float()
    seg_weights = seg_weights.float()

    if valid_mask is None:
        valid_mask = torch.ones_like(seg_weights)
    valid_mask = valid_mask.float()

    effective_seg_weights = seg_weights * valid_mask

    seg_loss = 0.5 * weighted_bce_with_logits(
        seg_logits, mask, effective_seg_weights
    ) + 0.5 * weighted_soft_dice_loss(
        seg_logits, mask, effective_seg_weights
    )

    # Soft distance-to-boundary target makes edge supervision tolerant to a few
    # pixels of uncertainty instead of demanding one exact boundary pixel.
    edge_bce_per_pixel = F.binary_cross_entropy_with_logits(
        edge_logits, soft_edge, reduction="none"
    )
    edge_bce = (edge_bce_per_pixel * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
    edge_dice = weighted_soft_dice_loss_general(edge_logits, soft_edge, valid_mask)
    edge_loss = 0.5 * edge_bce + 0.5 * edge_dice

    total = seg_loss + cfg.edge_loss_weight * edge_loss
    return total, seg_loss.detach(), edge_loss.detach()


# ============================================================================
# 11. METRICS
# ============================================================================


def pixel_confusion_counts(
    pred_binary: np.ndarray, target: np.ndarray
) -> Tuple[int, int, int, int]:
    p = pred_binary.astype(bool)
    t = target.astype(bool)
    tp = int(np.logical_and(p, t).sum())
    fp = int(np.logical_and(p, ~t).sum())
    fn = int(np.logical_and(~p, t).sum())
    tn = int(np.logical_and(~p, ~t).sum())
    return tp, fp, fn, tn


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
    iou = tp / (tp + fp + fn + 1e-12)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-12)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "accuracy": float(accuracy),
    }


def boundary_match_counts(
    pred_binary: np.ndarray, target: np.ndarray, tolerance_px: int
) -> Tuple[int, int, int, int]:
    pred_b = binary_boundary(pred_binary)
    true_b = binary_boundary(target)

    tol = max(1, int(tolerance_px))
    true_d = binary_dilation(true_b, iterations=tol)
    pred_d = binary_dilation(pred_b, iterations=tol)

    matched_pred = int(np.logical_and(pred_b, true_d).sum())
    pred_total = int(pred_b.sum())
    matched_true = int(np.logical_and(true_b, pred_d).sum())
    true_total = int(true_b.sum())
    return matched_pred, pred_total, matched_true, true_total


def boundary_metrics_from_counts(
    matched_pred: int, pred_total: int, matched_true: int, true_total: int
) -> Dict[str, float]:
    if pred_total == 0 and true_total == 0:
        return {"boundary_precision": 1.0, "boundary_recall": 1.0, "boundary_f1": 1.0}

    precision = matched_pred / (pred_total + 1e-12)
    recall = matched_true / (true_total + 1e-12)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
    return {
        "boundary_precision": float(precision),
        "boundary_recall": float(recall),
        "boundary_f1": float(f1),
    }


# ============================================================================
# 12. FULL-AREA DETERMINISTIC VALIDATION
# ============================================================================


def pad_tile(
    image_tile: np.ndarray,
    mask_tile: np.ndarray,
    edge_tile: np.ndarray,
    weight_tile: np.ndarray,
    patch_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, w = image_tile.shape
    valid = np.zeros((patch_size, patch_size), dtype=np.float32)
    valid[:h, :w] = 1.0

    img = np.zeros((patch_size, patch_size), dtype=np.float32)
    msk = np.zeros((patch_size, patch_size), dtype=np.float32)
    edg = np.zeros((patch_size, patch_size), dtype=np.float32)
    wgt = np.zeros((patch_size, patch_size), dtype=np.float32)

    img[:h, :w] = image_tile
    msk[:h, :w] = mask_tile
    edg[:h, :w] = edge_tile
    wgt[:h, :w] = weight_tile

    # Reflect-fill only the image outside the valid region when possible.
    if h < patch_size or w < patch_size:
        padded = np.pad(
            image_tile,
            ((0, patch_size - h), (0, patch_size - w)),
            mode="reflect" if h > 1 and w > 1 else "edge",
        )
        img[:, :] = padded[:patch_size, :patch_size]

    return img, msk, edg, wgt, valid


def _new_validation_accumulator() -> dict:
    return {
        "tp": 0, "fp": 0, "fn": 0, "tn": 0,
        "b_match_pred": 0, "b_pred_total": 0,
        "b_match_true": 0, "b_true_total": 0,
        "loss_weighted": 0.0, "valid_pixels": 0.0,
    }


def _update_validation_accumulator(
    acc: dict,
    tp: int, fp: int, fn: int, tn: int,
    mp: int, pt: int, mt: int, tt: int,
    loss_weighted: float, valid_pixels: float,
) -> None:
    acc["tp"] += int(tp)
    acc["fp"] += int(fp)
    acc["fn"] += int(fn)
    acc["tn"] += int(tn)
    acc["b_match_pred"] += int(mp)
    acc["b_pred_total"] += int(pt)
    acc["b_match_true"] += int(mt)
    acc["b_true_total"] += int(tt)
    acc["loss_weighted"] += float(loss_weighted)
    acc["valid_pixels"] += float(valid_pixels)


def _finalize_validation_accumulator(acc: dict) -> Dict[str, float]:
    metrics = metrics_from_counts(acc["tp"], acc["fp"], acc["fn"], acc["tn"])
    metrics.update(
        boundary_metrics_from_counts(
            acc["b_match_pred"], acc["b_pred_total"],
            acc["b_match_true"], acc["b_true_total"],
        )
    )
    metrics["loss"] = acc["loss_weighted"] / max(acc["valid_pixels"], 1.0)
    return metrics


@torch.inference_mode()
def validate_full_areas(
    model: nn.Module,
    val_samples: Sequence[dict],
    device: torch.device,
    cfg: Config,
    use_amp: bool,
    model_label: str = "raw",
) -> dict:
    """
    Deterministic full-area validation.

    Returns:
      overall  - all validation masks pooled by pixels
      by_year  - 1961 / 1978 / 1990 separately
      by_mask  - one row per validation source area

    This tells us whether instability comes from one epoch/domain rather than
    hiding everything inside one global F1 score.
    """
    model.eval()

    overall_acc = _new_validation_accumulator()
    year_acc = {int(y): _new_validation_accumulator() for y in sorted({s["year"] for s in val_samples})}
    mask_rows: List[dict] = []

    for sample in tqdm(val_samples, desc=f"Full-area validation ({model_label})"):
        image, mask = load_full_sample(sample)
        soft_edge, seg_weights = create_boundary_information(mask, cfg)

        h, w = image.shape
        prob_map = np.zeros((h, w), dtype=np.float32)
        sample_loss_weighted = 0.0
        sample_valid_pixels = 0.0

        for y in range(0, h, cfg.patch_size):
            for x in range(0, w, cfg.patch_size):
                y2 = min(y + cfg.patch_size, h)
                x2 = min(x + cfg.patch_size, w)

                img_t, msk_t, edg_t, wgt_t, valid_t = pad_tile(
                    image[y:y2, x:x2],
                    mask[y:y2, x:x2].astype(np.float32),
                    soft_edge[y:y2, x:x2],
                    seg_weights[y:y2, x:x2],
                    cfg.patch_size,
                )

                image_3ch = to_imagenet_3ch(img_t)[None]
                image_tensor = torch.from_numpy(image_3ch).float().to(device)
                mask_tensor = torch.from_numpy(msk_t[None, None]).float().to(device)
                edge_tensor = torch.from_numpy(edg_t[None, None]).float().to(device)
                valid_tensor = torch.from_numpy(valid_t[None, None]).float().to(device)
                weight_tensor = torch.from_numpy(wgt_t[None, None]).float().to(device)

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    seg_logits, edge_logits = model(image_tensor)
                    loss, _, _ = calculate_loss(
                        seg_logits,
                        edge_logits,
                        mask_tensor,
                        edge_tensor,
                        weight_tensor,
                        cfg,
                        valid_mask=valid_tensor,
                    )

                probs = torch.sigmoid(seg_logits)[0, 0].float().cpu().numpy()
                valid_h, valid_w = y2 - y, x2 - x
                prob_map[y:y2, x:x2] = probs[:valid_h, :valid_w]

                valid_pixels = float(valid_t.sum())
                sample_loss_weighted += float(loss.item()) * valid_pixels
                sample_valid_pixels += valid_pixels

        pred = (prob_map >= cfg.threshold).astype(np.uint8)
        tp, fp, fn, tn = pixel_confusion_counts(pred, mask)
        mp, pt, mt, tt = boundary_match_counts(
            pred, mask, cfg.boundary_metric_tolerance_px
        )

        _update_validation_accumulator(
            overall_acc, tp, fp, fn, tn, mp, pt, mt, tt,
            sample_loss_weighted, sample_valid_pixels,
        )
        _update_validation_accumulator(
            year_acc[int(sample["year"])], tp, fp, fn, tn, mp, pt, mt, tt,
            sample_loss_weighted, sample_valid_pixels,
        )

        sample_acc = _new_validation_accumulator()
        _update_validation_accumulator(
            sample_acc, tp, fp, fn, tn, mp, pt, mt, tt,
            sample_loss_weighted, sample_valid_pixels,
        )
        sm = _finalize_validation_accumulator(sample_acc)
        mask_rows.append({
            "model": model_label,
            "mask": int(sample["id"]),
            "year": int(sample["year"]),
            **sm,
        })

    return {
        "overall": _finalize_validation_accumulator(overall_acc),
        "by_year": {
            year: _finalize_validation_accumulator(acc)
            for year, acc in year_acc.items()
        },
        "by_mask": mask_rows,
    }


# ============================================================================
# 13. CHECKPOINTING / RESUME
# ============================================================================


def make_checkpoint(
    epoch: int,
    model: nn.Module,
    ema: EpochEMA,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    best_scores: dict,
    epochs_without_improvement: int,
    history: List[dict],
    year_history: List[dict],
    mask_history: List[dict],
    train_samples: Sequence[dict],
    val_samples: Sequence[dict],
    cfg: Config,
) -> dict:
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_scores": dict(best_scores),
        "epochs_without_improvement": epochs_without_improvement,
        "history": history,
        "year_history": year_history,
        "mask_history": mask_history,
        "train_ids": [int(s["id"]) for s in train_samples],
        "val_ids": [int(s["id"]) for s in val_samples],
        "config": asdict(cfg),
        "rng_state": get_rng_state(),
    }


def make_inference_artifact(
    epoch: int,
    state_dict: Dict[str, torch.Tensor],
    metrics: dict,
    model_kind: str,
    train_samples: Sequence[dict],
    val_samples: Sequence[dict],
    cfg: Config,
) -> dict:
    """Small, clean checkpoint intended for later prediction/evaluation."""
    return {
        "epoch": int(epoch),
        "model_kind": model_kind,
        "model_state_dict": state_dict,
        "metrics": dict(metrics),
        "train_ids": [int(s["id"]) for s in train_samples],
        "val_ids": [int(s["id"]) for s in val_samples],
        "config": asdict(cfg),
    }


def load_checkpoint(
    path: Path,
    model: nn.Module,
    ema: EpochEMA,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    train_samples: Sequence[dict],
    val_samples: Sequence[dict],
    cfg: Config,
    device: torch.device,
):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    expected_train = [int(s["id"]) for s in train_samples]
    expected_val = [int(s["id"]) for s in val_samples]
    if checkpoint.get("train_ids") != expected_train or checkpoint.get("val_ids") != expected_val:
        raise RuntimeError(
            "Checkpoint train/validation split does not match the current split. "
            "Use a different output folder or remove the old checkpoint."
        )

    old_cfg = checkpoint.get("config", {})
    critical_keys = [
        "train_years",
        "patch_size",
        "encoder_name",
        "decoder_attention_type",
        "boundary_tolerance_px",
        "edge_sigma_px",
        "use_amp_on_cuda",
        "encoder_learning_rate",
        "decoder_learning_rate",
        "freeze_encoder_batchnorm",
        "replace_decoder_batchnorm_with_groupnorm",
        "groupnorm_max_groups",
        "use_epoch_ema",
        "ema_decay",
        "source_year",
        "evaluation_years",
        "excluded_masks",
        "balanced_source_train_count",
        "balanced_subset_seed",
        "final_eval_base_split",
        "use_frozen_source_normalization",
        "normalization_percentile_low",
        "normalization_percentile_high",
    ]
    current_cfg = asdict(cfg)
    for key in critical_keys:
        if str(old_cfg.get(key)) != str(current_cfg.get(key)):
            raise RuntimeError(
                f"Checkpoint configuration mismatch for '{key}': "
                f"checkpoint={old_cfg.get(key)} current={current_cfg.get(key)}"
            )

    model.load_state_dict(checkpoint["model_state_dict"])
    ema.load_state_dict(checkpoint.get("ema_state_dict", {}))
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    for opt_state in optimizer.state.values():
        for key, value in list(opt_state.items()):
            if isinstance(value, torch.Tensor):
                opt_state[key] = value.to(device)

    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])
    restore_rng_state(checkpoint.get("rng_state", {}))

    start_epoch = int(checkpoint["epoch"]) + 1
    best_scores = dict(checkpoint.get("best_scores", {}))
    defaults = {
        "raw_f1": 0.0,
        "ema_f1": 0.0,
        "ema_boundary_f1": 0.0,
        "ema_combined": 0.0,
    }
    for k, v in defaults.items():
        best_scores.setdefault(k, v)

    no_improve = int(checkpoint.get("epochs_without_improvement", 0))
    history = list(checkpoint.get("history", []))
    year_history = list(checkpoint.get("year_history", []))
    mask_history = list(checkpoint.get("mask_history", []))

    print(f"\nRESUMED from completed epoch {checkpoint['epoch']} -> starting epoch {start_epoch}")
    return start_epoch, best_scores, no_improve, history, year_history, mask_history


# ============================================================================
# 14. TRAIN ONE EPOCH
# ============================================================================


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    cfg: Config,
    use_amp: bool,
) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    running_loss = 0.0
    running_seg_loss = 0.0
    running_edge_loss = 0.0
    seen_batches = 0
    tp = fp = fn = tn = 0

    loop = tqdm(loader, desc="Training", leave=False)

    for step, (image, mask, soft_edge, seg_weights, sample_id) in enumerate(loop):
        image = image.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        soft_edge = soft_edge.to(device, non_blocking=True)
        seg_weights = seg_weights.to(device, non_blocking=True)

        if not torch.isfinite(image).all():
            raise RuntimeError(
                f"Non-finite INPUT detected at training step {step + 1}, mask{int(sample_id.item())}."
            )
        if not torch.isfinite(mask).all() or not torch.isfinite(soft_edge).all() or not torch.isfinite(seg_weights).all():
            raise RuntimeError(
                f"Non-finite TARGET detected at training step {step + 1}, mask{int(sample_id.item())}."
            )

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            seg_logits, edge_logits = model(image)

            if not torch.isfinite(seg_logits).all() or not torch.isfinite(edge_logits).all():
                raise RuntimeError(
                    f"Non-finite MODEL OUTPUT detected at training step {step + 1}, "
                    f"mask{int(sample_id.item())}. Reduce LR / disable AMP."
                )

            loss, seg_loss, edge_loss = calculate_loss(
                seg_logits,
                edge_logits,
                mask,
                soft_edge,
                seg_weights,
                cfg,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite LOSS detected at training step {step + 1}, mask{int(sample_id.item())}."
                )
            scaled_loss = loss / cfg.accumulation_steps

        scaler.scale(scaled_loss).backward()

        should_step = (
            (step + 1) % cfg.accumulation_steps == 0
            or (step + 1) == len(loader)
        )
        if should_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            pred = (torch.sigmoid(seg_logits) >= cfg.threshold).detach().cpu().numpy()
            target = mask.detach().cpu().numpy()
            p = pred.astype(bool)
            t = target.astype(bool)
            tp += int(np.logical_and(p, t).sum())
            fp += int(np.logical_and(p, ~t).sum())
            fn += int(np.logical_and(~p, t).sum())
            tn += int(np.logical_and(~p, ~t).sum())

        running_loss += float(loss.item())
        running_seg_loss += float(seg_loss.item())
        running_edge_loss += float(edge_loss.item())
        seen_batches += 1

        metrics = metrics_from_counts(tp, fp, fn, tn)
        loop.set_postfix(loss=f"{running_loss / seen_batches:.4f}", f1=f"{metrics['f1']:.3f}")

    result = metrics_from_counts(tp, fp, fn, tn)
    result.update(
        {
            "loss": running_loss / max(seen_batches, 1),
            "seg_loss": running_seg_loss / max(seen_batches, 1),
            "edge_loss": running_edge_loss / max(seen_batches, 1),
        }
    )
    return result


def run_final_cross_epoch_evaluation(
    model: nn.Module,
    final_eval_samples: Sequence[dict],
    device: torch.device,
    cfg: Config,
    use_amp: bool,
    paths: Dict[str, Path],
) -> dict:
    """
    Evaluate the selected checkpoint ONCE across historical epochs.

    Selection is already complete using 1961 source validation only.
    Therefore 1978/1990 labels cannot influence optimization, LR scheduling,
    threshold choice, or checkpoint selection.
    """
    checkpoint_path = paths["best_ema_combined_model"]
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "Best EMA combined checkpoint is missing:\n"
            f"{checkpoint_path}"
        )

    try:
        artifact = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        artifact = torch.load(checkpoint_path, map_location="cpu")

    model.load_state_dict(artifact["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    selected_epoch = int(artifact["epoch"])
    source_selection_metrics = dict(artifact.get("metrics", {}))

    print("\n" + "=" * 78)
    print("FINAL ONE-TIME CROSS-EPOCH EVALUATION")
    print("=" * 78)
    print(
        f"Selected checkpoint: EMA combined, epoch {selected_epoch}, "
        f"chosen using {cfg.source_year} SOURCE validation only."
    )
    print(
        "Target-year labels were NOT used during training, scheduler updates, "
        "threshold tuning, or checkpoint selection."
    )

    bundle = validate_full_areas(
        model,
        final_eval_samples,
        device,
        cfg,
        use_amp,
        model_label="selected_ema_source_only",
    )

    by_year_rows = []
    for year, metrics in sorted(bundle["by_year"].items()):
        combined = (
            cfg.combined_f1_weight * metrics["f1"]
            + cfg.combined_boundary_weight * metrics["boundary_f1"]
        )
        role = (
            "source_validation"
            if int(year) == int(cfg.source_year)
            else "target_holdout"
        )
        by_year_rows.append(
            {
                "source_year": int(cfg.source_year),
                "evaluation_year": int(year),
                "role": role,
                "selected_epoch": selected_epoch,
                **metrics,
                "combined_score": combined,
            }
        )

    pd.DataFrame(by_year_rows).to_csv(
        paths["cross_epoch_by_year_csv"],
        index=False,
    )

    mask_rows = []
    for metrics in bundle["by_mask"]:
        row = dict(metrics)
        row["source_year"] = int(cfg.source_year)
        row["selected_epoch"] = selected_epoch
        row["role"] = (
            "source_validation"
            if int(row["year"]) == int(cfg.source_year)
            else "target_holdout"
        )
        mask_rows.append(row)

    pd.DataFrame(mask_rows).to_csv(
        paths["cross_epoch_by_mask_csv"],
        index=False,
    )

    summary = {
        "protocol": "strict_source_only_cross_epoch",
        "source_year": int(cfg.source_year),
        "evaluation_years": [int(y) for y in cfg.evaluation_years],
        "selected_checkpoint": str(checkpoint_path),
        "selected_epoch": selected_epoch,
        "checkpoint_selection_data": f"{cfg.source_year}_source_validation_only",
        "checkpoint_selection_metric": "EMA combined = 0.6*F1 + 0.4*BoundaryF1",
        "threshold": float(cfg.threshold),
        "normalization": "frozen_source_training_statistics_only",
        "target_labels_used_for_selection": False,
        "source_selection_metrics": source_selection_metrics,
        "by_year": by_year_rows,
    }
    save_json(paths["cross_epoch_summary_json"], summary)

    print("\nCROSS-EPOCH RESULTS")
    for row in by_year_rows:
        print(
            f"  {row['evaluation_year']} ({row['role']}): "
            f"F1={row['f1']:.4f} IoU={row['iou']:.4f} "
            f"BoundaryF1={row['boundary_f1']:.4f} "
            f"Combined={row['combined_score']:.4f}"
        )

    print("\nSaved:")
    print(" ", paths["cross_epoch_by_year_csv"])
    print(" ", paths["cross_epoch_by_mask_csv"])
    print(" ", paths["cross_epoch_summary_json"])

    return summary


# ============================================================================
# 15. MAIN TRAINING PROGRAM
# ============================================================================


def main() -> None:
    paths = get_paths(CFG)
    set_seed(CFG.seed)

    print("=" * 78)
    print("V6 STRICT SOURCE-ONLY CROSS-EPOCH BUILDING SEGMENTATION")
    print(f"SOURCE YEAR: {CFG.source_year}")
    print("=" * 78)
    print("DATA_DIR:", paths["data_dir"])
    print("OUTPUT_DIR:", paths["out_dir"])
    print("YEAR MAPPING: CORRECTED")
    print("  1961: 1-7, 10-11, 14, 16-22")
    print("  1978: 8-9, 12-13, 15, 23-31")
    print("  1990: 32-44")
    print(f"  EXCLUDED FROM ALL ROLES: {list(CFG.excluded_masks)}")
    print(
        f"  BALANCED SOURCE TRAIN SIZE: {CFG.balanced_source_train_count} "
        f"(selection seed={CFG.balanced_subset_seed})"
    )

    if not paths["data_dir"].exists():
        raise FileNotFoundError(f"DATA_DIR does not exist: {paths['data_dir']}")

    if CFG.patch_size % 32 != 0:
        raise ValueError("patch_size must be divisible by 32 for the ResNet50 encoder.")

    # Discover all years needed for final evaluation, but do NOT use target
    # samples to determine training/selection.
    all_samples = find_samples(paths["data_dir"], CFG.evaluation_years)

    excluded_set = {int(x) for x in CFG.excluded_masks}
    all_samples = [
        s for s in all_samples
        if int(s["id"]) not in excluded_set
    ]

    print(
        f"Found {len(all_samples)} TIFF + SHP pairs for evaluation years "
        f"{CFG.evaluation_years} after exclusions"
    )
    print(f"EXCLUDED MASKS: {sorted(excluded_set)}")
    for year in CFG.evaluation_years:
        ids = [s["id"] for s in all_samples if s["year"] == year]
        print(f"  {year}: {ids}")

    preflight_samples(all_samples, CFG, paths["preflight_csv"])

    source_train, source_val, final_eval_samples = build_source_only_protocol(
        all_samples,
        CFG,
        paths["split_csv"],
    )

    print("\nSTRICT SOURCE-ONLY PROTOCOL")
    print(
        f"SOURCE TRAIN ({CFG.source_year} only):",
        [s["id"] for s in source_train],
    )
    print(
        f"SOURCE VAL   ({CFG.source_year} only; controls model selection):",
        [s["id"] for s in source_val],
    )
    print(
        "FINAL HELD-OUT EVAL (used only after model selection):",
        [(s["id"], s["year"]) for s in final_eval_samples],
    )

    # ------------------------------------------------------------------
    # STRICT SOURCE-ONLY NORMALIZATION
    # ------------------------------------------------------------------
    normalization_stats = estimate_or_load_source_normalization(
        source_train,
        CFG,
        paths["source_normalization_json"],
    )
    write_normalization_diagnostics(
        final_eval_samples,
        normalization_stats,
        paths["normalization_diagnostics_csv"],
    )

    save_json(paths["config_json"], asdict(CFG))
    save_json(
        paths["protocol_info_json"],
        {
            "experiment_id": "CE1978_V6_FINAL100_SEED2026_BAL10_EXCL41",
            "label": "V6 final-100 balanced-10 source 1978, training seed 2026, corrected years, mask41 excluded",
            "architecture": "Selected V6: U-Net++/ResNet50 + FrozenBN + GN + EMA + boundary-aware loss",
            "source_year": int(CFG.source_year),
            "evaluation_years": [int(y) for y in CFG.evaluation_years],
            "year_mapping_version": "corrected_by_dataset_author_2026_09_12",
            "old_split_year_column_used": False,
            "fixed_split_mask_ids_preserved": True,
            "excluded_masks": [int(x) for x in CFG.excluded_masks],
            "exclusion_reason": "dataset-quality exclusion specified by dataset author",
            "balanced_source_control": True,
            "balanced_source_train_count": int(CFG.balanced_source_train_count),
            "balanced_subset_seed": int(CFG.balanced_subset_seed),
            "training_ids": [int(s["id"]) for s in source_train],
            "source_validation_ids": [int(s["id"]) for s in source_val],
            "final_evaluation_ids": [int(s["id"]) for s in final_eval_samples],
            "checkpoint_selection": "source-year validation only",
            "target_years_seen_during_training": False,
            "target_years_used_for_checkpoint_selection": False,
            "normalization": "frozen from source-training imagery only",
            "epoch_budget": int(CFG.epochs),
            "threshold": float(CFG.threshold),
        },
    )

    # ----------------------------------------------------------------------
    # Device
    # ----------------------------------------------------------------------
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"\nCUDA GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {vram_gb:.2f} GB")
        print(f"PyTorch CUDA runtime: {torch.version.cuda}")
        print(
            f"Automatic mixed precision (AMP): "
            f"{'ON' if CFG.use_amp_on_cuda else 'OFF (FP32 stability mode)'}"
        )
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        print("\nCUDA not available -> CPU training")

    use_amp = device.type == "cuda" and CFG.use_amp_on_cuda

    # ----------------------------------------------------------------------
    # Selected V6 model -- architecture unchanged
    # ----------------------------------------------------------------------
    print("\nBuilding selected V6 model...")
    model = build_model(CFG).to(device)

    encoder_bn = sum(
        isinstance(m, nn.BatchNorm2d)
        for m in model.network.encoder.modules()
    )
    decoder_bn = sum(
        isinstance(m, nn.BatchNorm2d)
        for m in model.network.decoder.modules()
    )
    decoder_gn = sum(
        isinstance(m, nn.GroupNorm)
        for m in model.network.decoder.modules()
    )
    print(f"Encoder BatchNorm layers (running stats frozen): {encoder_bn}")
    print(f"Decoder BatchNorm layers remaining: {decoder_bn}")
    print(f"Decoder GroupNorm layers: {decoder_gn}")
    print(
        f"Epoch-wise EMA: {'ON' if CFG.use_epoch_ema else 'OFF'} "
        f"(decay={CFG.ema_decay})"
    )
    print("Architecture additions beyond V6: NONE")
    print("Target-year validation during training: OFF")
    print("Target-derived normalization statistics: OFF")

    encoder_params = [
        p for p in model.network.encoder.parameters()
        if p.requires_grad
    ]
    decoder_params = [
        p
        for module in (
            model.network.decoder,
            model.network.segmentation_head,
            model.edge_head,
        )
        for p in module.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": CFG.encoder_learning_rate},
            {"params": decoder_params, "lr": CFG.decoder_learning_rate},
        ],
        weight_decay=CFG.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = EpochEMA(CFG.ema_decay)

    train_dataset = TrainingDataset(source_train, CFG)
    train_loader = DataLoader(
        train_dataset,
        batch_size=CFG.batch_size,
        shuffle=False,
        num_workers=CFG.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(CFG.num_workers > 0),
    )

    start_epoch = 1
    best_scores = {
        "raw_f1": 0.0,
        "ema_f1": 0.0,
        "ema_boundary_f1": 0.0,
        "ema_combined": 0.0,
    }
    epochs_without_improvement = 0
    history: List[dict] = []
    year_history: List[dict] = []
    mask_history: List[dict] = []

    if CFG.resume_if_available and paths["last_checkpoint"].exists():
        (
            start_epoch,
            best_scores,
            epochs_without_improvement,
            history,
            year_history,
            mask_history,
        ) = load_checkpoint(
            paths["last_checkpoint"],
            model,
            ema,
            optimizer,
            scheduler,
            scaler,
            source_train,
            source_val,
            CFG,
            device,
        )

    # If training is already complete, still allow the final one-time evaluation
    # to be regenerated safely from the saved selected checkpoint.
    if start_epoch <= CFG.epochs:
        try:
            for epoch in range(start_epoch, CFG.epochs + 1):
                print("\n" + "=" * 78)
                print(f"EPOCH {epoch}/{CFG.epochs}")
                print("=" * 78)

                train_dataset.set_epoch(epoch)

                try:
                    train_metrics = train_one_epoch(
                        model,
                        train_loader,
                        optimizer,
                        scaler,
                        device,
                        CFG,
                        use_amp,
                    )
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and device.type == "cuda":
                        torch.cuda.empty_cache()
                        print(
                            "\nCUDA OUT OF MEMORY. The last completed checkpoint is safe.\n"
                            "Keep batch_size=1 and reduce patch_size only in a NEW "
                            "experiment folder if necessary."
                        )
                    raise

                # ----------------------------------------------------------
                # SOURCE-YEAR validation ONLY
                # ----------------------------------------------------------
                raw_bundle = validate_full_areas(
                    model,
                    source_val,
                    device,
                    CFG,
                    use_amp,
                    model_label="raw",
                )
                raw_val = raw_bundle["overall"]
                raw_val["combined_score"] = (
                    CFG.combined_f1_weight * raw_val["f1"]
                    + CFG.combined_boundary_weight * raw_val["boundary_f1"]
                )

                if CFG.use_epoch_ema:
                    ema.update(model)

                if (
                    CFG.use_epoch_ema
                    and CFG.validate_raw_and_ema
                    and ema.is_ready()
                ):
                    raw_state_cpu = _cpu_model_state(model)
                    _load_cpu_state_into_model(model, ema.shadow)
                    ema_bundle = validate_full_areas(
                        model,
                        source_val,
                        device,
                        CFG,
                        use_amp,
                        model_label="ema",
                    )
                    _load_cpu_state_into_model(model, raw_state_cpu)
                    del raw_state_cpu
                else:
                    ema_bundle = raw_bundle

                ema_val = ema_bundle["overall"]
                ema_val["combined_score"] = (
                    CFG.combined_f1_weight * ema_val["f1"]
                    + CFG.combined_boundary_weight * ema_val["boundary_f1"]
                )

                # Scheduler sees SOURCE validation only.
                monitor_score = ema_val["combined_score"]
                scheduler.step(monitor_score)

                encoder_lr = float(optimizer.param_groups[0]["lr"])
                decoder_lr = float(optimizer.param_groups[1]["lr"])

                row = {
                    "epoch": epoch,
                    "source_year": int(CFG.source_year),
                    "validation_scope": "source_year_only",
                    "encoder_learning_rate": encoder_lr,
                    "decoder_learning_rate": decoder_lr,
                    "train_loss": train_metrics["loss"],
                    "train_f1": train_metrics["f1"],
                    "train_iou": train_metrics["iou"],
                    "train_precision": train_metrics["precision"],
                    "train_recall": train_metrics["recall"],
                    "raw_val_loss": raw_val["loss"],
                    "raw_val_f1": raw_val["f1"],
                    "raw_val_iou": raw_val["iou"],
                    "raw_val_precision": raw_val["precision"],
                    "raw_val_recall": raw_val["recall"],
                    "raw_val_boundary_f1": raw_val["boundary_f1"],
                    "raw_val_combined": raw_val["combined_score"],
                    "ema_val_loss": ema_val["loss"],
                    "ema_val_f1": ema_val["f1"],
                    "ema_val_iou": ema_val["iou"],
                    "ema_val_precision": ema_val["precision"],
                    "ema_val_recall": ema_val["recall"],
                    "ema_val_boundary_f1": ema_val["boundary_f1"],
                    "ema_val_boundary_precision": ema_val["boundary_precision"],
                    "ema_val_boundary_recall": ema_val["boundary_recall"],
                    "ema_val_combined": ema_val["combined_score"],
                    "ema_updates": ema.num_updates,
                }
                history.append(row)
                pd.DataFrame(history).to_csv(
                    paths["history_csv"],
                    index=False,
                )

                # These diagnostics contain SOURCE validation only during training.
                for label, bundle in (("raw", raw_bundle), ("ema", ema_bundle)):
                    for year, metrics in bundle["by_year"].items():
                        combined = (
                            CFG.combined_f1_weight * metrics["f1"]
                            + CFG.combined_boundary_weight
                            * metrics["boundary_f1"]
                        )
                        year_history.append(
                            {
                                "epoch": epoch,
                                "model": label,
                                "year": int(year),
                                "role": "source_validation",
                                **metrics,
                                "combined_score": combined,
                            }
                        )

                    for metrics in bundle["by_mask"]:
                        mask_history.append(
                            {
                                "epoch": epoch,
                                "role": "source_validation",
                                **metrics,
                            }
                        )

                pd.DataFrame(year_history).to_csv(
                    paths["year_metrics_csv"],
                    index=False,
                )
                pd.DataFrame(mask_history).to_csv(
                    paths["mask_metrics_csv"],
                    index=False,
                )

                print(
                    f"Train: loss={train_metrics['loss']:.4f} "
                    f"F1={train_metrics['f1']:.4f} "
                    f"IoU={train_metrics['iou']:.4f}"
                )
                print(
                    f"SOURCE RAW ({CFG.source_year}): "
                    f"loss={raw_val['loss']:.4f} "
                    f"F1={raw_val['f1']:.4f} "
                    f"IoU={raw_val['iou']:.4f} "
                    f"BoundaryF1={raw_val['boundary_f1']:.4f} "
                    f"Combined={raw_val['combined_score']:.4f}"
                )
                print(
                    f"SOURCE EMA ({CFG.source_year}): "
                    f"loss={ema_val['loss']:.4f} "
                    f"F1={ema_val['f1']:.4f} "
                    f"IoU={ema_val['iou']:.4f} "
                    f"BoundaryF1={ema_val['boundary_f1']:.4f} "
                    f"Combined={ema_val['combined_score']:.4f}"
                )
                target_years = [
                    int(y) for y in CFG.evaluation_years
                    if int(y) != int(CFG.source_year)
                ]
                print(
                    f"{'/'.join(str(y) for y in target_years)} target validation: "
                    "NOT RUN (prevents target-guided model selection)"
                )
                print(
                    f"LR: encoder={encoder_lr:.2e} "
                    f"decoder={decoder_lr:.2e}"
                )

                raw_f1_improved = raw_val["f1"] > best_scores["raw_f1"]
                ema_f1_improved = ema_val["f1"] > best_scores["ema_f1"]
                ema_boundary_improved = (
                    ema_val["boundary_f1"]
                    > best_scores["ema_boundary_f1"]
                )
                ema_combined_improved = (
                    ema_val["combined_score"]
                    > best_scores["ema_combined"]
                )

                if raw_f1_improved:
                    best_scores["raw_f1"] = raw_val["f1"]
                if ema_f1_improved:
                    best_scores["ema_f1"] = ema_val["f1"]
                if ema_boundary_improved:
                    best_scores["ema_boundary_f1"] = ema_val["boundary_f1"]
                if ema_combined_improved:
                    best_scores["ema_combined"] = ema_val["combined_score"]
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                ema_state_for_save = ema.shadow if ema.is_ready() else None

                if raw_f1_improved:
                    raw_state_for_save = _cpu_model_state(model)
                    artifact = make_inference_artifact(
                        epoch,
                        raw_state_for_save,
                        raw_val,
                        "raw_best_f1_source_validation",
                        source_train,
                        source_val,
                        CFG,
                    )
                    atomic_torch_save(
                        artifact,
                        paths["best_raw_f1_model"],
                    )
                    print(
                        f"BEST SOURCE RAW F1 UPDATED: "
                        f"{best_scores['raw_f1']:.4f}"
                    )

                if ema_state_for_save is not None and ema_f1_improved:
                    artifact = make_inference_artifact(
                        epoch,
                        ema_state_for_save,
                        ema_val,
                        "ema_best_f1_source_validation",
                        source_train,
                        source_val,
                        CFG,
                    )
                    atomic_torch_save(
                        artifact,
                        paths["best_ema_f1_model"],
                    )

                if ema_state_for_save is not None and ema_boundary_improved:
                    artifact = make_inference_artifact(
                        epoch,
                        ema_state_for_save,
                        ema_val,
                        "ema_best_boundary_source_validation",
                        source_train,
                        source_val,
                        CFG,
                    )
                    atomic_torch_save(
                        artifact,
                        paths["best_ema_boundary_model"],
                    )

                if ema_state_for_save is not None and ema_combined_improved:
                    artifact = make_inference_artifact(
                        epoch,
                        ema_state_for_save,
                        ema_val,
                        "ema_best_combined_source_validation",
                        source_train,
                        source_val,
                        CFG,
                    )
                    atomic_torch_save(
                        artifact,
                        paths["best_ema_combined_model"],
                    )
                    print(
                        f"BEST SOURCE EMA COMBINED UPDATED: "
                        f"{best_scores['ema_combined']:.4f}"
                    )

                checkpoint = make_checkpoint(
                    epoch,
                    model,
                    ema,
                    optimizer,
                    scheduler,
                    scaler,
                    best_scores,
                    epochs_without_improvement,
                    history,
                    year_history,
                    mask_history,
                    source_train,
                    source_val,
                    CFG,
                )
                atomic_torch_save(
                    checkpoint,
                    paths["last_checkpoint"],
                )
                print(
                    f"Saved resume checkpoint: "
                    f"{paths['last_checkpoint']}"
                )

                # Final 100-epoch protocol: patience is set to 75 so normal runs
                # complete the full budget.
                if (
                    epochs_without_improvement
                    >= CFG.early_stopping_patience
                ):
                    print(
                        f"\nEarly stopping after "
                        f"{CFG.early_stopping_patience} source-validation "
                        "epochs without improvement."
                    )
                    break

        except KeyboardInterrupt:
            print(
                "\nTraining interrupted. last_checkpoint.pt contains the "
                "last FULLY COMPLETED epoch. Run this same script again."
            )
            return
    else:
        print(
            f"\nTraining already completed through epoch "
            f"{start_epoch - 1}. Regenerating final cross-epoch evaluation."
        )

    print("\nSOURCE-ONLY TRAINING FINISHED")
    print(f"Best SOURCE RAW F1:          {best_scores['raw_f1']:.4f}")
    print(f"Best SOURCE EMA F1:          {best_scores['ema_f1']:.4f}")
    print(
        f"Best SOURCE EMA Boundary F1: "
        f"{best_scores['ema_boundary_f1']:.4f}"
    )
    print(
        f"Best SOURCE EMA Combined:    "
        f"{best_scores['ema_combined']:.4f}"
    )

    # ------------------------------------------------------------------
    # FINAL TARGET EVALUATION -- exactly once after source-only selection
    # ------------------------------------------------------------------
    run_final_cross_epoch_evaluation(
        model=model,
        final_eval_samples=final_eval_samples,
        device=device,
        cfg=CFG,
        use_amp=use_amp,
        paths=paths,
    )


if __name__ == "__main__":
    main()
