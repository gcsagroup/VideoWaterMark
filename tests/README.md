# 测试链路

本目录同时包含单元回归测试和真实视频端到端评估。真实视频评估主体由原 `core/evaluate.py` 迁入，不改变历史评分方法。

## 真实视频评估

- `run_video_evaluation.py`：可直接运行的入口，复用 `pipeline.py test` 参数处理。
- `video_evaluation.py`：检测镜头 → 规划片段 → 随机/指定消息嵌入 → 对比视频 → 四种扰动 → 提取评分 → 原视频负对照。
- `summarize_video_evaluation.py`：生成 `REPORT.md` 和 `summary.json`。
- `core/` 继续提供实际嵌入、提取、媒体和协议实现；旧评估模块保留兼容导入。

从仓库根目录运行，沿用随机 303 比特测试的消息生成方式。若使用 [Hugging Face 权重](https://huggingface.co/GCSA-AiLab/VideoWaterMark)，请额外传入 `--checkpoint weights/model.safetensors`。

```bash
.venv/bin/python tests/run_video_evaluation.py --config config.yaml --fill-capacity
```

默认输入 `test_dataset/valid/`，输出在配置的输出父目录下新建独立运行目录；不会覆盖旧发布结果。`--device` 默认沿用配置。也可以显式选择输入、文件名模式和新的输出路径：

```bash
.venv/bin/python tests/run_video_evaluation.py --config config.yaml --device cpu --valid test_dataset/valid --pattern '*.mp4' --fill-capacity --output test_dataset/output/new_evaluation
```

兼容入口：`./run.sh test --fill-capacity`。两者最终调用同一个 `tests/video_evaluation.py::run_evaluation`。

历史运行 `release_20261015_113145` 使用最终权重、随机种子20261008、重复消息模式及容量填充，在8个视频15段上评估。要复现其配置请参照该目录 `source_snapshot/effective_config.json`；本入口不强制覆盖用户当前配置。

四种条件为：编码输出（默认H.264 CRF18）、再编码（CRF23）、宽高各50%后编码（CRF18）、半分辨率再编码（CRF23）。实际参数取config。秘密载荷按发送端已知窗口评分，RS失败使用raw payload，不因CRC失败归零；另记录盲提取完整消息、元数据/UUID读取和负对照。它们不等同于训练512编码比特准确率。此链路不评估完整时序质量门槛。

运行输出含 `report.json`、`REPORT.md`、`summary.json`、每视频 `expected.bits.txt`、`embed/watermarked.mp4`、`embed/comparison.mp4` 以及各扰动/提取结果。源码快照现在包含本tests目录。发布版多语言报告及预览仍由 `tools/publish_release_report.py` 生成。

## 单元与回归测试

```bash
./run_tests.sh
```

该入口只发现 `test_*.py`。真实视频入口不使用这个前缀，避免普通单元测试意外执行整套数据集及GPU评估。
