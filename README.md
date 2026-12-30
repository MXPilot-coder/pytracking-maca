# PyTracking · MetaX C550

[简体中文](README.zh-CN.md) · [English](README.md) · [Evaluation](bundle/EVALUATION.md) · [MXPilot](https://github.com/MXPilot-coder/mxpilot)

**ATOM box scoring, iterative refinement and scale updates**

Repeated local development checks · 2026-12-22  
The 2 required candidate runs recorded 960 element comparisons against CPU references with zero tolerance violations. Counts include repeated comparisons. Formal E2/E3 qualification and performance evaluation remain open.

> Uses random weights and synthetic translations. No tracking benchmark was run.

## Verify the saved results first

Install Git and Python 3.10+. After cloning, this step needs no network, model or GPU.

```bash
git clone https://github.com/MXPilot-coder/pytracking-maca.git
cd pytracking-maca
python3 -IB verify.py
cd bundle
python3 -IB evaluate.py --verify
```

`VERIFIED` means the manifests and recorded checks agree. Inspect the [results](bundle/results.json) and [case table](bundle/EVALUATION.md).

## Inspect the changes

The [original bundle](bundle/) contains the tests, pinned inputs, patch and measured results. The links below open the complete modified files. For a full checkout including unchanged upstream files, stay in `bundle/` and follow the next section.

- [`ltr/models/bbreg/atom_iou_net.py`](adapted/ltr/models/bbreg/atom_iou_net.py)
- [`pytracking/__init__.py`](adapted/pytracking/__init__.py)

## Prepare the patched source

[GPL-3.0](bundle/LICENSE) · [7eb9e74bd3d40e29dbcec444902237da13de247b](https://github.com/visionml/pytracking/tree/7eb9e74bd3d40e29dbcec444902237da13de247b) · [Patch](bundle/candidate.diff)

```bash
curl --fail --location --proto "=https" --proto-redir "=https" https://codeload.github.com/visionml/pytracking/tar.gz/7eb9e74bd3d40e29dbcec444902237da13de247b -o upstream.tar.gz
python3 -IB evaluate.py --check-patch --archive upstream.tar.gz
python3 -IB evaluate.py --export patched-src --archive upstream.tar.gz
```

Export writes to a new directory. The test runner uses separate temporary trees. It leaves your working checkout untouched.

## Replay on C550

The recorded setup used one MetaX C550 slice, MACA 3.10.2.6, PyTorch 2.10.0+metax3.10.2.6 and Python 3.12. Use a Linux account without root privileges on a MetaX PyTorch installation. Keep vendor packages available in a fresh virtual environment.

```bash
python3.12 -m venv --system-site-packages .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: --no-deps --require-hashes -r requirements.txt
python3 -IB evaluate.py --run --archive upstream.tar.gz
```

Each successful case prints `REPLAY_OK`. The requirements list contains only extra wheels. Check [environment.json](bundle/environment.json) for the base environment.

## Compare with the original files

- [ltr/models/bbreg/atom_iou_net.py](https://github.com/visionml/pytracking/blob/7eb9e74bd3d40e29dbcec444902237da13de247b/ltr/models/bbreg/atom_iou_net.py)
- [pytracking/__init__.py](https://github.com/visionml/pytracking/blob/7eb9e74bd3d40e29dbcec444902237da13de247b/pytracking/__init__.py)

[Release checksums](release.json) · [Test scripts](bundle/tests/) · [Case records](bundle/records/)
