"""Assemble the inference comparison from completed per-record benchmarks."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results/reviewer2/inference_table'


def read(path):
    return json.loads(path.read_text())


def main():
    validated = read(ROOT/'results/inference_latency_exp21_v100/validated_test_index.json')
    expected = sorted(int(x[0]) for x in validated['records'])
    rows = []
    for key, label in [('exp21_cached', 'Ours (3 views, cached views)'),
                       ('astromer2_1000', 'Astromer-2'), ('falco_1000', 'FALCO'),
                       ('astromer2_200', 'Astromer-2 (configured length)'),
                       ('falco_200', 'FALCO (configured length)')]:
        d = read(OUT/key/'summary.json')
        with (OUT/key/'measurements.csv').open() as f:
            records = list(csv.DictReader(f))
        assert sorted(int(r['source_index']) for r in records) == expected, key
        assert d['metadata']['source_count'] == len(expected)
        rows.append(dict(model=label, source=key, length=d['metadata']['length'],
                         parameters=d['metadata']['parameters'],
                         latency_ms=d['total_ms']['mean'],
                         throughput_sources_s=d['serial_items_per_s'],
                         peak_allocated_mib=d['peak_allocated_mib']['max'],
                         p95_ms=d['total_ms']['p95'], n=len(records)))
    fresh = read(ROOT/'results/inference_latency_exp21_v100/summary.json')
    assert fresh['complete'] and fresh['total_ms']['n'] == len(expected)
    rows.insert(1, dict(model='Ours (3 views, fresh GLS)', source='inference_latency_exp21_v100',
                        length=1000, parameters=11140992, latency_ms=fresh['total_ms']['mean'],
                        throughput_sources_s=fresh['serial_sources_per_second'],
                        peak_allocated_mib=fresh['peak_allocated_mib']['max'],
                        p95_ms=fresh['total_ms']['p95'], n=len(expected)))
    with (OUT/'table.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def table(items):
        lines = ['| Model | Parameters | Inference latency | Throughput (sources/s) | Peak GPU memory |',
                 '|---|---:|---:|---:|---:|']
        for r in items:
            lines.append(f'| {r["model"]} | {r["parameters"]/1e6:.2f}M | {r["latency_ms"]:.2f} ms | '
                         f'{r["throughput_sources_s"]:.2f} | {r["peak_allocated_mib"]:.2f} MiB |')
        return '\n'.join(lines)

    text = ('Single-source inference on one NVIDIA V100-SXM2-32GB, FP32, both g/r bands, '
            '7,956 StarEmbed test records. The main comparison uses a padded length of 1,000 per view. '
            'Values are mean latency and maximum PyTorch allocated memory over the test set.\n\n'
            +table(rows[:4])+'\n\n'
            'Throughput is serial batch-one throughput, calculated as 1,000 / mean latency (ms); '
            'it is not maximum batched throughput. Timed regions include CPU preparation, host-to-device transfer, '
            'all encoder calls, concatenation and return of the representation to CPU. Disk/Arrow reads, '
            'checkpoint loading, warmup and file writing are excluded. Fresh-GLS inference additionally '
            'includes 1,000,000 trial periods per band and view construction. Cached inference assumes '
            'all three views, including phase-folded data, are already available in host RAM.\n\n'
            'The earlier 27.83 ms value measures only the encoder stage within the fresh-GLS run; '
            'it is not a separately timed cached-input pipeline. Likewise, 218.83 MiB is the fresh-GLS '
            'pipeline peak and should not be assigned to cached inference. Memory includes model weights '
            'and live tensors, but excludes CUDA context, allocator-reserved memory and host RAM.\n\n'
            'The saved baseline extraction configurations use 200 points. Their corresponding measurements are:\n\n'
            +table(rows[4:])+'\n\n'
            'Parameters are counted from the loaded checkpoint models (11,140,992 / 3,160,065 / 3,160,833); '
            'reusing an encoder for two bands does not double its parameter count. These counts include '
            'retained reconstruction heads in baseline model objects; downstream classifiers are excluded. '
            'Baselines retain their configured normalization and index-time inputs. FALCO uses the '
            'validated attention backend that avoids non-finite outputs for left-padded causal inputs. '
            'All checkpoints load strictly and all timed output embeddings are finite.\n\n'
            'Fresh-GLS numbers reuse the previously completed full-test measurement; other rows are new '
            'full-test runs on the same GPU type, with each process having a dedicated GPU. The 1,000-point '
            'baseline rows control input length; they do not correspond to the previously reported '
            '200-point classification evaluation.\n\n'
            'Artifacts: `results/reviewer2/inference_table/table.csv` and the per-model '
            '`measurements.csv` / `summary.json` files.\n')
    (ROOT/'rebuttal_compute_table.md').write_text(text)
    scripts = ['benchmark_reviewer2_cached.py', 'benchmark_reviewer2_compute.py',
               'benchmark_starembed_latency.py', 'report_reviewer2_inference_table.py']
    (OUT/'validation.json').write_text(json.dumps(dict(
        all_new_runs_match_test_indices=True, records=len(expected),
        scripts_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in scripts}), indent=2)+'\n')
    print(table(rows[:4]))
    print('\nConfigured baseline lengths:\n'+table(rows[4:]))


if __name__ == '__main__':
    main()
