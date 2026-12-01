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
    output_dir_name: str = "training_results_gn_ema_v6"
    # Reuse the EXACT same train/validation split as the earlier run
    # so this is a clean ablation rather than a different experiment.
    reuse_split_from_dir_name: str = "training_results_stable_v3"

    # Which years participate in THIS training experiment.
    # Later you can change this to (1961,), (1978,), (1990,), (1961, 1978), etc.
    train_years: Tuple[int, ...] = (1961, 1978, 1990)

    # Reproducibility
    seed: int = 42
    validation_fraction: float = 0.20

    # GTX 1650 / 4 GB-safe starting point
    patch_size: int = 192
    batch_size: int = 1
    accumulation_steps: int = 4  # effective batch ~= 4 optimizer samples
    num_workers: int = 0         # safest on Windows + Rasterio/GeoPandas

    # Training
    # New architecture = new experiment. Start with a 3-epoch smoke test.
    # After it succeeds, change only this to 40 and rerun; the checkpoint resumes.
    epochs: int = 25
    encoder_learning_rate: float = 3e-5
    decoder_learning_rate: float = 1e-4
    weight_decay: float = 1e-4

    # GTX 1650 stability: use full FP32 by default. AMP can be enabled later
    # only after a stable smoke test.
    use_amp_on_cuda: bool = False
    early_stopping_patience: int = 15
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
    if 1 <= mask_number <= 22:
        return 1961
    if 23 <= mask_number <= 31:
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


# ============================================================================
# 6. RASTER / VECTOR READING
# ============================================================================


def read_grayscale_normalized(src: rasterio.io.DatasetReader) -> np.ndarray:
    """
    Read historical raster, convert RGB to grayscale when needed, and normalize
    robustly to [0, 1] using the valid pixels of this image.

    NOTE: this is deterministic per-image photometric normalization. For a later
    strict source-only domain-generalization experiment, we should revisit the
    normalization protocol and freeze it from source training data only.
    """
    data = src.read().astype(np.float32)
    if data.shape[0] >= 3:
        image = 0.299 * data[0] + 0.587 * data[1] + 0.114 * data[2]
    else:
        image = data[0]

    valid = (src.dataset_mask() > 0) & np.isfinite(image)
    values = image[valid]
    if values.size == 0:
        raise RuntimeError(f"Raster has no valid pixels: {src.name}")

    low = float(np.percentile(values, 1.0))
    high = float(np.percentile(values, 99.0))
    if high <= low:
        low = float(values.min())
        high = float(values.max())
    if high <= low:
        # Constant image; avoid division by zero.
        result = np.zeros_like(image, dtype=np.float32)
        result[valid] = 0.5
        return result

    image = np.clip((image - low) / (high - low), 0.0, 1.0)
    image[~valid] = 0.0
    return image.astype(np.float32)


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


# ============================================================================
# 15. MAIN TRAINING PROGRAM
# ============================================================================


def main() -> None:
    paths = get_paths(CFG)
    set_seed(CFG.seed)

    print("=" * 78)
    print("Historical Building Segmentation - GN + FrozenBN + EMA U-Net++/ResNet50")
    print("=" * 78)
    print("DATA_DIR:", paths["data_dir"])
    print("OUTPUT_DIR:", paths["out_dir"])

    if not paths["data_dir"].exists():
        raise FileNotFoundError(f"DATA_DIR does not exist: {paths['data_dir']}")

    if CFG.patch_size % 32 != 0:
        raise ValueError("patch_size must be divisible by 32 for the ResNet50 encoder.")

    samples = find_samples(paths["data_dir"], CFG.train_years)
    print(f"Found {len(samples)} TIFF + SHP pairs for years {CFG.train_years}")
    for year in CFG.train_years:
        ids = [s["id"] for s in samples if s["year"] == year]
        print(f"  {year}: {ids}")

    preflight_samples(samples, CFG, paths["preflight_csv"])
    train_samples, val_samples = get_or_create_split(samples, CFG, paths["split_csv"])

    print("\nTRAIN masks:", [s["id"] for s in train_samples])
    print("VAL masks:  ", [s["id"] for s in val_samples])
    save_json(paths["config_json"], asdict(CFG))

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
    # Model
    # ----------------------------------------------------------------------
    print("\nBuilding model...")
    model = build_model(CFG).to(device)

    encoder_bn = sum(isinstance(m, nn.BatchNorm2d) for m in model.network.encoder.modules())
    decoder_bn = sum(isinstance(m, nn.BatchNorm2d) for m in model.network.decoder.modules())
    decoder_gn = sum(isinstance(m, nn.GroupNorm) for m in model.network.decoder.modules())
    print(f"Encoder BatchNorm layers (running stats frozen): {encoder_bn}")
    print(f"Decoder BatchNorm layers remaining: {decoder_bn}")
    print(f"Decoder GroupNorm layers: {decoder_gn}")
    print(f"Epoch-wise EMA: {'ON' if CFG.use_epoch_ema else 'OFF'} (decay={CFG.ema_decay})")
    print("Cross-attention/four-stream fusion: OFF for this clean stability ablation")

    # Encoder BN running statistics are frozen, while BN affine parameters remain
    # trainable. All trainable encoder parameters are included below.
    encoder_params = [p for p in model.network.encoder.parameters() if p.requires_grad]
    decoder_params = [
        p
        for module in (model.network.decoder, model.network.segmentation_head, model.edge_head)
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

    # Monitor the smoothed EMA combined metric rather than a noisy single-epoch
    # raw F1. This is deliberate because both segmentation and boundary quality
    # matter for the article.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ema = EpochEMA(CFG.ema_decay)

    train_dataset = TrainingDataset(train_samples, CFG)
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
            train_samples,
            val_samples,
            CFG,
            device,
        )

    if start_epoch > CFG.epochs:
        print(f"Checkpoint already completed epoch {start_epoch - 1}; CFG.epochs={CFG.epochs}.")
        return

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
                        "Keep batch_size=1 and reduce patch_size to 160 or 128 "
                        "(divisible by 32), then use a NEW output_dir_name."
                    )
                raise

            # --------------------------------------------------------------
            # RAW model full-area validation
            # --------------------------------------------------------------
            raw_bundle = validate_full_areas(
                model,
                val_samples,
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

            # --------------------------------------------------------------
            # Update epoch-wise EMA from the just-trained RAW model
            # --------------------------------------------------------------
            if CFG.use_epoch_ema:
                ema.update(model)

            if CFG.use_epoch_ema and CFG.validate_raw_and_ema and ema.is_ready():
                # Save raw state on CPU, temporarily load EMA into the same GPU
                # model (no second model in VRAM), validate, then restore raw.
                raw_state_cpu = _cpu_model_state(model)
                _load_cpu_state_into_model(model, ema.shadow)
                ema_bundle = validate_full_areas(
                    model,
                    val_samples,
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

            # Smoothed monitor controls LR and early stopping.
            monitor_score = ema_val["combined_score"]
            scheduler.step(monitor_score)
            encoder_lr = float(optimizer.param_groups[0]["lr"])
            decoder_lr = float(optimizer.param_groups[1]["lr"])

            # --------------------------------------------------------------
            # Main history
            # --------------------------------------------------------------
            row = {
                "epoch": epoch,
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
            pd.DataFrame(history).to_csv(paths["history_csv"], index=False)

            # --------------------------------------------------------------
            # Per-year and per-mask diagnostics (raw + EMA)
            # --------------------------------------------------------------
            for label, bundle in (("raw", raw_bundle), ("ema", ema_bundle)):
                for year, metrics in bundle["by_year"].items():
                    combined = (
                        CFG.combined_f1_weight * metrics["f1"]
                        + CFG.combined_boundary_weight * metrics["boundary_f1"]
                    )
                    year_history.append({
                        "epoch": epoch,
                        "model": label,
                        "year": int(year),
                        **metrics,
                        "combined_score": combined,
                    })

                for metrics in bundle["by_mask"]:
                    mask_history.append({"epoch": epoch, **metrics})

            pd.DataFrame(year_history).to_csv(paths["year_metrics_csv"], index=False)
            pd.DataFrame(mask_history).to_csv(paths["mask_metrics_csv"], index=False)

            # --------------------------------------------------------------
            # Console summary
            # --------------------------------------------------------------
            print(
                f"Train: loss={train_metrics['loss']:.4f} "
                f"F1={train_metrics['f1']:.4f} IoU={train_metrics['iou']:.4f}"
            )
            print(
                f"RAW:   loss={raw_val['loss']:.4f} F1={raw_val['f1']:.4f} "
                f"IoU={raw_val['iou']:.4f} BoundaryF1={raw_val['boundary_f1']:.4f} "
                f"Combined={raw_val['combined_score']:.4f}"
            )
            print(
                f"EMA:   loss={ema_val['loss']:.4f} F1={ema_val['f1']:.4f} "
                f"IoU={ema_val['iou']:.4f} BoundaryF1={ema_val['boundary_f1']:.4f} "
                f"Combined={ema_val['combined_score']:.4f}"
            )

            print("EMA by year:")
            for year in sorted(ema_bundle["by_year"]):
                ym = ema_bundle["by_year"][year]
                print(
                    f"  {year}: F1={ym['f1']:.4f} IoU={ym['iou']:.4f} "
                    f"BoundaryF1={ym['boundary_f1']:.4f}"
                )
            print(f"LR: encoder={encoder_lr:.2e} decoder={decoder_lr:.2e}")

            # --------------------------------------------------------------
            # Best-model tracking
            # --------------------------------------------------------------
            raw_f1_improved = raw_val["f1"] > best_scores["raw_f1"]
            ema_f1_improved = ema_val["f1"] > best_scores["ema_f1"]
            ema_boundary_improved = ema_val["boundary_f1"] > best_scores["ema_boundary_f1"]
            ema_combined_improved = ema_val["combined_score"] > best_scores["ema_combined"]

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

            # Prepare states once for best-model artifacts.
            raw_state_for_save = None
            ema_state_for_save = ema.shadow if ema.is_ready() else None

            if raw_f1_improved:
                raw_state_for_save = _cpu_model_state(model)
                artifact = make_inference_artifact(
                    epoch, raw_state_for_save, raw_val, "raw_best_f1",
                    train_samples, val_samples, CFG,
                )
                atomic_torch_save(artifact, paths["best_raw_f1_model"])
                print(f"BEST RAW F1 UPDATED: {best_scores['raw_f1']:.4f}")

            if ema_state_for_save is not None and ema_f1_improved:
                artifact = make_inference_artifact(
                    epoch, ema_state_for_save, ema_val, "ema_best_f1",
                    train_samples, val_samples, CFG,
                )
                atomic_torch_save(artifact, paths["best_ema_f1_model"])
                print(f"BEST EMA F1 UPDATED: {best_scores['ema_f1']:.4f}")

            if ema_state_for_save is not None and ema_boundary_improved:
                artifact = make_inference_artifact(
                    epoch, ema_state_for_save, ema_val, "ema_best_boundary",
                    train_samples, val_samples, CFG,
                )
                atomic_torch_save(artifact, paths["best_ema_boundary_model"])
                print(f"BEST EMA BOUNDARY F1 UPDATED: {best_scores['ema_boundary_f1']:.4f}")

            if ema_state_for_save is not None and ema_combined_improved:
                artifact = make_inference_artifact(
                    epoch, ema_state_for_save, ema_val, "ema_best_combined",
                    train_samples, val_samples, CFG,
                )
                atomic_torch_save(artifact, paths["best_ema_combined_model"])
                print(f"BEST EMA COMBINED UPDATED: {best_scores['ema_combined']:.4f}")

            # Always save the LAST COMPLETED epoch for exact resume.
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
                train_samples,
                val_samples,
                CFG,
            )
            atomic_torch_save(checkpoint, paths["last_checkpoint"])
            print(f"Saved resume checkpoint: {paths['last_checkpoint']}")

            if epochs_without_improvement >= CFG.early_stopping_patience:
                print(
                    f"\nEarly stopping after {CFG.early_stopping_patience} epochs "
                    "without improvement in EMA combined score."
                )
                break

    except KeyboardInterrupt:
        print(
            "\nTraining interrupted by user. last_checkpoint.pt contains the "
            "last FULLY COMPLETED epoch. Run this same script again to resume."
        )
        return

    print("\nTRAINING FINISHED")
    print(f"Best RAW F1:          {best_scores['raw_f1']:.4f}")
    print(f"Best EMA F1:          {best_scores['ema_f1']:.4f}")
    print(f"Best EMA Boundary F1: {best_scores['ema_boundary_f1']:.4f}")
    print(f"Best EMA Combined:    {best_scores['ema_combined']:.4f}")
    print("Best EMA combined model:", paths["best_ema_combined_model"])
    print("Resume checkpoint:", paths["last_checkpoint"])
    print("History CSV:", paths["history_csv"])
    print("Per-year CSV:", paths["year_metrics_csv"])
    print("Per-mask CSV:", paths["mask_metrics_csv"])


if __name__ == "__main__":
    main()
