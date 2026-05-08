# competition_package

本目录是当前比赛数据的发布工作区，包含训练集、测试集分包、平台模板、内部 ground truth 以及划分清单。

## 1. 当前核对结论

已按后端当前实现完成一致性核对，结论如下：

- 后端评分逻辑固定使用 `35 x 20` 网格，共 `700` 个预测列，列头顺序为 `image_name -> row_1_col_1 -> ... -> row_20_col_35`。
- `submission_templates/phase_a_submission_template.csv` 与 `submission_templates/phase_b_submission_template.csv` 的表头与后端 `backend/scoring.py` 完全一致。
- `ground_truth/phase_a.csv` 与 `ground_truth/phase_b.csv` 与后端实际加载的 `backend/ground_truth/phase_a.csv`、`backend/ground_truth/phase_b.csv` 字节级一致。
- `test_phase1/images` 中的 `200` 张图像与 `phase_a` 的 ground truth / 模板行名及顺序一致。
- `test_phase2/images` 中的 `800` 张图像与 `phase_b` 的 ground truth / 模板行名及顺序一致。
- 当前验证报告见 `validation_report.json`，划分清单见 `split_manifest.csv`。

## 2. 目录说明

- `train/images/`: 训练图像，共 `2000` 张。
- `train/labels/`: 训练标注，共 `2000` 份，对应 `train/images/`。
- `test_phase1/images/`: 初赛测试集 A，共 `200` 张，仅图像。
- `test_phase2/images/`: 决赛测试集 B，共 `800` 张，仅图像。
- `reserve/images/`: 预留图像，共 `1000` 张。
- `reserve/labels/`: 预留标注，共 `1000` 份。
- `submission_templates/`: 平台提交模板。
- `submission_guides/`: 列顺序说明与行名索引说明。
- `ground_truth/`: 平台内部评分用 ground truth，无表头版本。
- `ground_truth_upload/`: 管理端上传用 ground truth，有表头版本。
- `split_manifest.csv`: 划分映射与源文件对应关系。
- `validation_report.json`: 划分后统计与校验结果。

## 3. 发布边界

今天是 `2026-04-14`。按当前赛程与后端元数据定义：

- 当前可公开发布的是训练集与 `Test Set A`（即 `test_phase1/images/`）。
- `Test Set B`（即 `test_phase2/images/`）计划在 `2026-04-23` 决赛阶段发放，不应在当前公开包中出现。
- `ground_truth/`、`ground_truth_upload/`、`reserve/labels/`、`split_manifest.csv`、`validation_report.json` 属于内部资料，不应对选手公开发布。

建议按两类产物管理：

- 内部完整包：供平台、运维、评测或备份使用。
- 当前公开包：仅供选手下载训练集、测试集 A、Phase A 提交模板与列说明。

## 4. 与平台提交逻辑的对应关系

- 平台当前上传接口接收的是单个 `CSV` 文件，不是压缩包。
- 每次提交必须覆盖当前开放阶段的全部测试图像。
- `phase_a` 需要 `200` 行预测，`phase_b` 需要 `800` 行预测。
- 标签取值范围是 `0` 到 `3`。
- 排行榜主分数使用 `Macro-F1`，同时返回整体 `Accuracy` 作为参考。

## 5. 生成来源

本目录由 `data/prepare_competition_dataset.py` 生成，核心划分规则如下：

- 固定随机种子：`20260410`
- 公开统一尺寸：`3568 x 2048`
- 公开统一网格：`35 x 20`
- 划分数量：
  - `train`: `2000`
  - `test_phase1`: `200`
  - `test_phase2`: `800`
  - `reserve`: `1000`
- 已检测出的 `2` 个网格异常样本被保留在 `reserve`，不进入公开分包。

## 6. 对外发布建议

如果现在要对外发包，建议只包含以下内容：

- `train/`
- `test_phase1/`
- `submission_templates/phase_a_submission_template.csv`
- `submission_guides/column_reference.csv`
- 本 `README.md`

如需同时给内部评测侧发包，再额外提供完整内部包即可。
