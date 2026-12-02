# Cross-temporal building footprint extraction from historical aerial imagery
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24739718.svg)](https://doi.org/10.5281/zenodo.24739718)

**Published Research Software — Version 1.0.0**

Permanently archived on Zenodo with DOI:
https://doi.org/10.5281/zenodo.24739718

This research extends a master's thesis in photogrammetry at the University of Tehran. It investigates boundary-aware building segmentation in historical grayscale aerial imagery from Casa Grande, Arizona (1961, 1978 and 1990).

## Research question

How does a segmentation model trained on one historical image acquisition period perform on imagery acquired in another period?

## Method

- V6 architecture: U-Net++ with ResNet50, scSE decoder attention, frozen encoder batch normalization, decoder group normalization, boundary-aware supervision and epoch-level exponential moving average.
- Three training years and three training seeds (42, 123, 2026), producing nine 100-epoch runs.
- Ten source-training regions per year; fixed region assignments across training seeds.
- Source-training normalization, source-year checkpoint selection and a fixed 0.5 segmentation threshold.

![Simplified V6 architecture](figures/v6_architecture.png)

## Recorded results

![Mean region F1 and standard deviation across three seeds](figures/temporal_transfer_f1.png)

| Training year | Evaluation 1961 | Evaluation 1978 | Evaluation 1990 |
|---|---:|---:|---:|
| 1961 | 0.7744 | 0.7922 | 0.8159 |
| 1978 | 0.8030 | 0.8356 | 0.8519 |
| 1990 | 0.7781 | 0.7710 | 0.8565 |

Diagonal entries are source-year validation scores. Other entries are cross-year evaluations on the recorded regions. On these regions, training on 1978 imagery yielded the highest mean cross-year F1 (0.8274 ± 0.0038 across three seeds). These are descriptive results, not evidence of statistical superiority or independent geographic generalization. Variation across training seeds does not measure uncertainty across geographic sites.

The archived architecture comparison reports combined validation scores of 0.8127 for V6 and 0.8110 for V11 (60% region F1, 40% boundary F1). The small difference is descriptive, not a significance claim.

![Cross-year performance across seeds](figures/cross_year_summary.png)

### Architecture comparison

![Archived architecture comparison](figures/architecture_comparison.png)

Scores are from the archived architecture-comparison table; they are descriptive validation results, not an independent test or a statistical significance assessment. The V3 run has 40 available epochs and V6–V12 have 25; the reported table selects the recorded best epochs.

## Verify the numerical summaries

From the repository root, with Python 3 installed:

```sh
python analysis/verify_results.py
```

This standard-library script checks 72 aggregate values against nine per-run CSV files. No datasets, GPU, third-party packages or training are required for this calculation. The check does not independently reproduce inference or training. On the author’s Windows machine, the check passed all 72 aggregate values using Python 3.13.5. The training launcher also passed its path-only check.

## Repository contents

| Path | Purpose |
|---|---|
| `analysis/` | Portable numerical verification |
| `figures/` | Figures derived from archived summaries |
| `final_multiseed100_scripts/` | Original final training implementations |
| `cross_epoch_final_multiseed100/` | Archived run settings, region splits and logs |
| `cross_epoch_final_multiseed100_summary/` | Aggregated results |
| `experiments/` | Selected architecture comparison table |
| `convergence_check_100/` | Recorded convergence analysis |
| `docs/` | Experimental limitations and reproduction notes |

## Reproduction status and limitations

See [reproduction notes](docs/reproduction.md) and [geographic overlap screening](docs/spatial_overlap_method.md). Training and evaluation regions can share geographic coverage, including across years. Prior model development may have reused evaluation regions. This is a retrospective temporal-transfer study, not a geographically independent benchmark. Full training reproduction is not yet demonstrated. See the [environment diagnostics](docs/environment.md). The repository focuses on the archived cross-year region protocol; it does not claim to report every exploratory evaluation.


## Related Master's Thesis Research

This project builds upon a separate MSc thesis in
Photogrammetry Engineering at the University of Tehran.

The original thesis investigates historical aerial
photogrammetry, 2D and 3D urban change monitoring,
building extraction, GIS and spatial statistical analysis.

[Explore the original MSc thesis research portfolio](https://github.com/AisunZa/historical-urban-change-monitoring-msc-thesis)

The implementations, experimental protocols and results
of the two projects are distinct.


## License

The archived research release is licensed under the
[Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

Please cite the research using the provided DOI when
reusing the licensed materials.
