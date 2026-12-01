# Reproduction status

## Supported now: checking archived numerical results

Run `python analysis/verify_results.py` from the repository root. This standard-library script checks 72 aggregate values against nine per-run CSV files. It does not independently reproduce model predictions or training.

## Training entry point (path-check mode tested; full training untested)

The original nine scripts remain unchanged. `train.py` selects one archived implementation and supplies explicit input, split and fresh output paths. The original split CSV is supplied in `protocol/data_split.csv` (copied unchanged from the archived V3 experiment). The historical year column is not authoritative; the final training implementation reconstructs the corrected year mapping. The launcher disables checkpoint resumption and requires an output directory that does not already exist and is outside both the repository and original data project.

Example, replacing paths with local paths:

```sh
python train.py --source-year 1978 --seed 42 --data-dir /path/to/masks --output-dir /path/to/new-run
```

This is a path check only. Add `--run` only if you intend to start full training with the archived 100-epoch configuration. Do not expect exact replication of checkpoint-resumed runs: this launcher starts fresh. Original imagery, reference shapefiles and model checkpoints are not supplied. The matching geospatial sidecar files are needed for training.

`requirements-training.in` inventories direct dependencies, but is not a tested version lock or installation instruction. PyTorch/CUDA and geospatial compatibility must be established separately. `python analysis/check_environment.py` reports available package metadata without modifying the environment or importing heavy libraries. It does not test GPU functionality or successful imports. ImageNet initialization may require downloading pretrained weights.

Full end-to-end reproducibility remains unverified. A separate smoke test with authorized datasets and a compatible environment is required before making that claim.
