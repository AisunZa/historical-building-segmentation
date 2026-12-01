"""Launch an archived final experiment with explicit input and fresh output paths.
Default mode only checks paths; --run starts full training.
"""
import argparse
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-year", type=int, required=True, choices=(1961, 1978, 1990))
    parser.add_argument("--seed", type=int, required=True, choices=(42, 123, 2026))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="Start full training; otherwise check paths only")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    output = args.output_dir.resolve()
    split = ROOT / "protocol" / "data_split.csv"
    scripts = list((ROOT / "final_multiseed100_scripts").glob(f"v6_final100_source{args.source_year}_seed{args.seed}_*.py"))
    if len(scripts) != 1:
        parser.error("Expected exactly one matching archived training script")
    if not data.is_dir() or not list(data.glob("*.tif")) or not list(data.glob("*.shp")):
        parser.error("Data directory must contain the original TIFF and shapefile inputs")
    if not split.is_file():
        parser.error("Original split CSV is missing")
    if output.exists() or output.is_relative_to(ROOT) or output.is_relative_to(data.parent):
        parser.error("Choose a new output directory outside both the repository and original data project")
    print("Archived script:", scripts[0].name)
    print("Data directory:", data)
    print("Split CSV:", split)
    print("New output directory:", output)
    if not args.run:
        print("PASS: path checks only. No training started or outputs written.")
        return
    spec = importlib.util.spec_from_file_location("archived_training", scripts[0])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if module.CFG.source_year != args.source_year or module.CFG.seed != args.seed:
        raise RuntimeError("Archived configuration does not match request")
    module.CFG = replace(module.CFG, data_dir=str(data), output_dir_name=str(output), reuse_split_from_dir_name=str(split.parent), resume_if_available=False)
    output.mkdir(parents=True, exist_ok=False)
    module.main()


if __name__ == "__main__":
    main()
