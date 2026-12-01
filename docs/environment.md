# Environment diagnostics

Observed on the author's Windows machine, 1 December 2026. Package metadata only; this is not a tested requirements lock or proof of the original training environment.

- Python 3.13.5 (base): numerical results check passed all 72 values; training launcher path checks passed.
- Conda `gpu`, Python 3.10.20: the following package versions were reported.

| Package | Observed version |
|---|---|
| numpy | 2.0.1 |
| pandas | 2.3.3 |
| opencv-python | 4.13.0.92 |
| scipy | 1.15.3 |
| torch | 2.5.1 |
| torchvision | 0.20.1 |
| tqdm | 4.68.2 |

GeoPandas, Rasterio, segmentation-models-pytorch, pyproj and opencv-python-headless were not detected in package metadata. The `gpuenv` environment reported Python 3.10.20 and NumPy 2.2.6, with the other queried packages not detected. No installation, successful imports, CUDA check or full training test was performed. See `requirements-training.in` for the direct dependency inventory.
