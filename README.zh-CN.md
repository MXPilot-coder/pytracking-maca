# PyTracking · MetaX C550

[简体中文](README.zh-CN.md) · [English](README.md) · [评测](bundle/EVALUATION.zh-CN.md) · [MXPilot](https://github.com/MXPilot-coder/mxpilot)

**ATOM 候选框评分、迭代优化与位置尺度更新**

开发阶段实卡重复测试 · 2026-12-22  
在补丁版的 2 组必测进程记录中，CPU 参考和设备输出共比较 960 个元素，零超差。含重复比较。此处记录的是功能结果，正式 E2/E3 和性能评估仍待完成。

> 随机权重和合成平移输入，未跑跟踪数据集。

## 先核对已有结果

电脑上只需 Git 和 Python 3.10+，克隆后无需联网、模型或显卡。

```bash
git clone https://github.com/MXPilot-coder/pytracking-maca.git
cd pytracking-maca
python3 -IB verify.py
cd bundle
python3 -IB evaluate.py --verify
```

看到 `VERIFIED` 表示文件摘要、测试清单和历史结果一致。查看[结果摘要](bundle/results.json)与[逐项记录](bundle/EVALUATION.zh-CN.md)。

## 阅读改动

[原始交付包](bundle/) 保留测试脚本、固定用例、补丁和实测记录。下方是按原路径导出的修改后完整文件。要生成包含未修改文件的源码树，请在上一步进入的 `bundle/` 中执行下一组命令。

- [`ltr/models/bbreg/atom_iou_net.py`](adapted/ltr/models/bbreg/atom_iou_net.py)
- [`pytracking/__init__.py`](adapted/pytracking/__init__.py)

## 取得上游代码和补丁

[GPL-3.0](bundle/LICENSE) · [7eb9e74bd3d40e29dbcec444902237da13de247b](https://github.com/visionml/pytracking/tree/7eb9e74bd3d40e29dbcec444902237da13de247b) · [补丁](bundle/candidate.diff)

```bash
curl --fail --location --proto "=https" --proto-redir "=https" https://codeload.github.com/visionml/pytracking/tar.gz/7eb9e74bd3d40e29dbcec444902237da13de247b -o upstream.tar.gz
python3 -IB evaluate.py --check-patch --archive upstream.tar.gz
python3 -IB evaluate.py --export patched-src --archive upstream.tar.gz
```

导出命令只写入全新的目录。测试器从相同压缩包单独解压和打补丁，不会读取或覆盖你的工作副本。

## 在 C550 上复跑

测试环境为单张 MetaX C550 切片、MACA 3.10.2.6、PyTorch 2.10.0+metax3.10.2.6 和 Python 3.12。在已安装沐曦版 PyTorch 的 Linux 环境中执行。用普通用户创建独立环境，保留厂商提供的基础包。

```bash
python3.12 -m venv --system-site-packages .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: --no-deps --require-hashes -r requirements.txt
python3 -IB evaluate.py --run --archive upstream.tar.gz
```

每组成功会输出 `REPLAY_OK`。依赖文件仅含实测时额外安装的包，基础环境见 [environment.json](bundle/environment.json)。

## 与上游原文件对照

- [ltr/models/bbreg/atom_iou_net.py](https://github.com/visionml/pytracking/blob/7eb9e74bd3d40e29dbcec444902237da13de247b/ltr/models/bbreg/atom_iou_net.py)
- [pytracking/__init__.py](https://github.com/visionml/pytracking/blob/7eb9e74bd3d40e29dbcec444902237da13de247b/pytracking/__init__.py)

[发布清单与逐文件摘要](release.json) · [测试脚本](bundle/tests/) · [原始记录](bundle/records/)
