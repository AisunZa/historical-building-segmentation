"""Verify published aggregates against the nine archived per-run CSV files.

Uses Python's standard library. Does not train or run inference.
"""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
YEARS = (1961, 1978, 1990)
SEEDS = (42, 123, 2026)
METRICS = {'f1': 'f1', 'iou': 'iou', 'boundary_f1': 'boundary_f1', 'combined': 'combined_score'}

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def main():
    values = {}
    for source in YEARS:
        for seed in SEEDS:
            path = ROOT / 'cross_epoch_final_multiseed100' / f'source{source}_seed{seed}' / 'cross_epoch_final_by_year.csv'
            rows = read_csv(path)
            if len(rows) != 3 or {int(r['evaluation_year']) for r in rows} != set(YEARS):
                raise ValueError(f'Unexpected evaluation years: {path}')
            for row in rows:
                if int(row['source_year']) != source:
                    raise ValueError(f'Unexpected source year: {path}')
                target = int(row['evaluation_year'])
                for name, field in METRICS.items():
                    values.setdefault((source,target,name), []).append(float(row[field]))
    summary = read_csv(ROOT / 'cross_epoch_final_multiseed100_summary' / 'transfer_mean_std_100.csv')
    if len(summary) != 9 or {(int(r['source_year']),int(r['evaluation_year'])) for r in summary} != {(s,t) for s in YEARS for t in YEARS}:
        raise ValueError('Unexpected aggregate source/target pairs')
    checks = 0
    for row in summary:
        source, target = int(row['source_year']), int(row['evaluation_year'])
        if int(row['n_seeds']) != len(SEEDS):
            raise ValueError('Incorrect seed count')
        for metric in METRICS:
            v = values[source,target,metric]
            for suffix, actual in [('mean',mean(v)), ('std',stdev(v))]:
                expected = float(row[f'{metric}_{suffix}'])
                if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f'Mismatch: {source}->{target} {metric}_{suffix}: {actual} vs {expected}')
                checks += 1
    print('Mean F1 across three training seeds (rows: source; columns: target)')
    print('       ' + ' '.join(f'{y:>8}' for y in YEARS))
    for s in YEARS:
        print(f'{s}   ' + ' '.join(f'{mean(values[s,t,"f1"]):8.4f}' for t in YEARS))
    print(f'PASS: {checks} aggregate values match nine archived runs.')
    print('This verifies arithmetic, not model training or inference.')

if __name__ == '__main__':
    main()
