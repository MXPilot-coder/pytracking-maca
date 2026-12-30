# PyTracking · Evaluation

[简体中文](README.zh-CN.md) · [English](README.md) · [Evaluation](EVALUATION.md) · [MXPilot](https://www.gitlink.org.cn/MXPilot/mxpilot)

## Inputs and checks

The following scripts generate inputs from fixed seeds. The table shows the initial seed for each process. Follow the JSON links for individual seeds and tensor statistics.

[case.py](tests/case.py) · [probe.py](tests/probe.py) · [test-suite.json](test-suite.json)

Device outputs must use visible device 0 and references must be on CPU. Require matching nonempty shapes and finite values. The per-element bound is `1e-4 + 1e-3 × abs(CPU)`. Exact fields require equality.

Stock and import-only controls must reproduce the recorded gap. A met criterion can be an expected failure. A dash indicates no numerical comparison.

|Case|Variant|Seed|Exit|Elements|Max absolute error|Criterion|
|---|---|---:|---:|---:|---:|---|
|[baseline](records/baseline.json)|stock|1903|1|0|—|Met|
|[evidence](records/evidence.json)|candidate|1903|0|480|5.438e-09|Met|
|[repeat](records/repeat.json)|candidate|7107|0|480|4.341e-09|Met|

## Run one case

Follow the [setup steps](README.md) first. This command replays a single candidate case.


```bash
python3 -IB evaluate.py --run --archive upstream.tar.gz --case evidence
```


## Troubleshooting

- If the archive digest differs, check the commit and archive source. Preserve the recorded hashes.
- Use an environment with one assigned visible GPU.
- If imports fail, check virtual environment activation and the vendor image. Keep the MetaX build of PyTorch installed.

## Evidence limits

Uses random weights and synthetic translations. No tracking benchmark was run. Counts include repeated comparisons. Formal E2/E3 qualification and performance evaluation remain open.

The replay supports a non-root account. Harness hashes, exit codes and numerical observations come from the local run. Structured records and log hashes omit host-specific paths.

Value assessment · 61.25/100 · 3/2/3/2/2 · workload, MACA gap, contribution, reuse, maintainability.
