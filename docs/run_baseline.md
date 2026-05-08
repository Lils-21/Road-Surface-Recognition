# ResNet18 Grid Baseline 运行说明

本 baseline 以整图为单位划分训练/验证集，训练时动态裁剪 `35 x 20 = 700` 个网格 patch，不会提前把 patch 保存到硬盘。

## 1. 安装依赖

```bash
python3 -m pip install -r requirements.txt
```

Apple Silicon Mac 会自动优先使用 `mps`，如果不可用则回退到 `cpu`。

## 2. 划分训练验证

```bash
python3 -m src.split_train_val \
  --images train/images \
  --labels train/labels \
  --out-dir outputs/splits \
  --val-ratio 0.2 \
  --seed 20260410
```

输出：

- `outputs/splits/train_images.txt`
- `outputs/splits/val_images.txt`

脚本会打印 train/val 图片数量，以及展开成网格后的四类标签数量。

## 3. 训练

```bash
python3 -m src.train \
  --images train/images \
  --labels train/labels \
  --train-list outputs/splits/train_images.txt \
  --val-list outputs/splits/val_images.txt \
  --out-dir outputs/exp_resnet18 \
  --epochs 8 \
  --batch-size 64 \
  --lr 1e-4 \
  --num-workers 0 \
  --patch-size 160 \
  --expand 0.15 \
  --pretrained
```

输出：

- `outputs/exp_resnet18/best_model.pth`
- `outputs/exp_resnet18/last_model.pth`
- `outputs/exp_resnet18/history.csv`
- `outputs/exp_resnet18/config.json`

如果 ImageNet 预训练权重下载失败，可以去掉 `--pretrained` 后重新运行。

## 4. 验证

```bash
python3 -m src.evaluate_val \
  --images train/images \
  --labels train/labels \
  --val-list outputs/splits/val_images.txt \
  --checkpoint outputs/exp_resnet18/best_model.pth \
  --out-dir outputs/exp_resnet18
```

输出：

- `outputs/exp_resnet18/val_metrics.json`
- `outputs/exp_resnet18/val_confusion_matrix.csv`

主要关注 `macro_f1`，不要只看 accuracy。

## 5. 预测并生成 Phase A 提交

```bash
python3 -m src.predict \
  --images test_phase1/images \
  --template phase_a_submission_template.csv \
  --checkpoint outputs/exp_resnet18/best_model.pth \
  --out outputs/submission_phase_a.csv \
  --batch-size 128 \
  --num-workers 0 \
  --patch-size 160 \
  --expand 0.15
```

输出：

- `outputs/submission_phase_a.csv`

预测脚本会严格保持模板中的 `image_name` 顺序和 `row_1_col_1 ... row_20_col_35` 列顺序，并在写出前检查 shape、NaN、标签取值范围和每张图 700 个预测是否完整。

## 6. 第三阶段：类别不平衡实验

当前任务的主指标是 `Macro-F1`，而训练集里 `normal` 数量远多于 `crack`、`repair`、`markline`。如果只看 accuracy，模型容易偏向正常网格；如果同时使用过强 class weights 和过强 WeightedRandomSampler，又可能把少数类过度放大，导致 `crack`、`repair` 互相混淆或错分到其他异常类。

第三阶段的训练脚本把不平衡处理拆成几组可控参数：

- `--weight-mode none|balanced|sqrt|log`：控制 loss 里的 class weights。
- `--weight-power`：当 `--weight-mode balanced` 时调节权重强度，例如 `0.5` 是 sqrt 级别。
- `--sampler-mode none|weighted|class_balanced_lite`：控制训练采样器。
- `--sampler-power`：控制温和采样器的强度。
- `--loss-type ce|focal` 和 `--focal-gamma`：选择 CE 或 Focal Loss。

推荐先生成 4 组实验命令：

```bash
python3 -m src.run_experiments
```

这些命令默认用于 Mac 本地快速比较：

- `--epochs 5`
- `--patch-size 128`
- `--expand 0.1`
- `--max-steps-per-epoch 2000`
- `--max-val-steps 1000`

比较实验时，优先看：

1. `val_macro_f1`
2. 如果 `val_macro_f1` 接近，再看 `crack` 和 `repair` 的 F1
3. 同时查看 `best_val_confusion_matrix.csv`，确认 crack/repair 主要错分成了什么

不要只看 `val_accuracy`。accuracy 高但 `crack` F1 很低的模型，比赛主指标通常不会好。

每次出现新的 best model 时，训练脚本会额外保存：

- `best_val_predictions.csv`
- `best_val_confusion_matrix.csv`

可以用下面命令分析错误：

```bash
python3 -m src.analyze_errors \
  --predictions outputs/exp_resnet18_a_lite/best_val_predictions.csv \
  --out-dir outputs/exp_resnet18_a_lite/error_analysis
```

输出：

- `error_analysis/error_summary.csv`

报告会重点打印 `crack -> normal/repair/markline` 和 `repair -> normal/crack/markline` 的数量与比例，方便判断下一轮该调采样、权重还是增强策略。
