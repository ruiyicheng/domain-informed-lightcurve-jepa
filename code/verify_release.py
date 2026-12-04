"""Verify release hashes and numerical summaries without third-party dependencies."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]

def read(name):
    with (ROOT/name).open(newline='') as f:
        return list(csv.DictReader(f))

def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-10), (a, b)

def check_summary(directory, keys, prefix='classification'):
    details = read(f'{directory}/{prefix}_per_seed.csv')
    summaries = read(f'{directory}/{prefix}_summary.csv')
    for row in summaries:
        group = [r for r in details if all(r[k] == row[k] for k in keys)]
        values = [float(r['macro_f1']) for r in group]
        assert values, (directory, row)
        assert len({r['seed'] for r in group}) == len(group)
        close(statistics.mean(values), row['macro_f1_mean'])
        count = row.get('n_seeds', row.get('n_head_seeds', row.get('n')))
        if count is not None: assert len(values) == int(count)
        if len(values) > 1: close(statistics.stdev(values), row['macro_f1_std'])
        else: assert not row['macro_f1_std']


def main():
    n = 0
    for line in (ROOT/'RELEASE_FILES.sha256').read_text().splitlines():
        digest, rel = line.split('  ', 1)
        path = ROOT/rel
        assert path.is_file(), rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, rel
        n += 1
    check_summary('results/lambda_sensitivity', ['lambda_value', 'method'])
    check_summary('results/reviewer2', ['variant', 'method'])
    check_summary('results/reviewer2', ['model', 'method'], 'astroco_classification')
    check_summary('results/reviewer2/astroco_s_leaves', ['length', 'method'])
    details = read('results/reviewer2/classwise_gls_gains_per_seed.csv')
    for r in read('results/reviewer2/classwise_gls_gains.csv'):
        group = [x for x in details if all(x[k] == r[k] for k in ['comparison', 'method', 'star_class'])]
        gain = [float(x['gain_pp']) for x in group]
        close(statistics.mean(gain), r['gain_pp'])
        if len(gain) > 1: close(statistics.stdev(gain), r['gain_sd'])
    for r in read('results/reviewer2/inference_table/table.csv'):
        close(1000/float(r['latency_ms']), r['throughput_sources_s'])
        assert int(r['n']) == 7956
        if r['source'] != 'inference_latency_exp21_v100':
            m = read(f"results/reviewer2/inference_table/{r['source']}/measurements.csv")
            assert len(m) == int(r['n'])
    d = json.loads((ROOT/'results/inference_latency_exp21_v100/summary.json').read_text())
    assert d['complete'] and d['total_ms']['n'] == 7956
    close(1000/d['total_ms']['mean'], d['serial_sources_per_second'])
    print(f'PASS: {n} file hashes; four classification suites; paired class-wise gains; final inference counts/throughput.')

if __name__ == '__main__':
    main()
