# Road Surface Recognition 项目说明

这份文档面向深度学习零基础初学者，目标是帮你看懂当前项目从“读入路面图片”到“生成比赛提交 CSV”的完整流程。

项目做的是一个网格分类任务：每张路面图片被固定切成 `20 x 35 = 700` 个小格子，模型需要判断每个格子属于哪一类路面状态。

四个类别定义在 `src/config.py`：

| 类别编号 | 类别名 | 含义 |
| --- | --- | --- |
| `0` | `normal` | 正常路面 |
| `1` | `crack` | 裂缝 |
| `2` | `repair` | 修补 |
| `3` | `markline` | 标线 |

## 1. 项目目录和主要文件

### 根目录文件

| 文件/目录 | 作用 |
| --- | --- |
| `README.md` | 数据包说明，描述训练集、测试集、提交模板和比赛网格规则。 |
| `requirements.txt` | Python 依赖列表，例如 PyTorch、torchvision、pandas、scikit-learn、OpenCV。 |
| `phase_a_submission_template.csv` | Phase A 提交模板，规定提交 CSV 的行顺序和 700 个网格列的列顺序。 |
| `column_reference.csv` | 网格列名参考，用来核对 `row_1_col_1` 到 `row_20_col_35` 的顺序。 |
| `train/images/` | 训练图片。每张图片都会被切成 700 个网格 patch。 |
| `train/labels/` | 训练标签。每张图片对应一个同名 `.txt` 标签文件。 |
| `test_phase1/images/` | Phase A 测试图片，没有标签，用于生成提交文件。 |
| `outputs/splits/` | 已生成的训练/验证图片名单，例如 `train_images.txt`、`val_images.txt`。 |
| `outputs/exp_*` | 训练实验输出目录，保存配置、训练历史和模型 checkpoint。 |
| `docs/run_baseline.md` | baseline 的运行命令说明。 |
| `docs/project_walkthrough.md` | 当前这份面向初学者的项目讲解文档。 |

### `src/` 代码文件

| 文件 | 作用 |
| --- | --- |
| `src/config.py` | 保存全项目共享常量：图片尺寸、网格行列数、类别数量和类别名。 |
| `src/grid_utils.py` | 计算某个网格在原图中的像素坐标，并从整张图中裁剪出单个网格 patch。 |
| `src/label_parser.py` | 读取比赛提供的 `.txt` 标签文件，把标签解析成一个 `20 x 35` 的数字矩阵。 |
| `src/dataset.py` | 定义 PyTorch `Dataset`，把图片和标签组织成模型可读取的样本。核心类是 `GridPatchDataset`。 |
| `src/model.py` | 构建模型，目前使用 torchvision 的 `ResNet18`，并把最后一层改成 4 分类。 |
| `src/train.py` | 训练入口。负责创建 Dataset/DataLoader、模型、Loss、Optimizer，循环训练多个 Epoch，并保存 checkpoint。 |
| `src/predict.py` | 预测入口。读取训练好的 checkpoint，对测试集每个网格预测类别，并生成提交 CSV。 |
| `src/evaluate_val.py` | 单独评估验证集 checkpoint，输出验证指标和混淆矩阵。 |
| `src/split_train_val.py` | 按图片级别划分训练集和验证集，并统计两个 split 的类别分布。 |
| `src/check_submission_template.py` | 检查提交模板的 shape、列名和网格列顺序是否符合比赛要求。 |
| `src/visualize_labels.py` | 把标签画到原图上，便于肉眼检查网格和标签是否对齐。 |
| `src/debug_dataset.py` | 调试脚本：检查某张训练图的标签矩阵、可视化结果，并导出部分异常 patch。 |
| `src/__init__.py` | 让 `src` 成为 Python package，支持 `python3 -m src.train` 这种运行方式。 |

## 2. 初学者需要先理解的几个概念

**图片不是直接整张送进模型。**  
当前 baseline 把一张大图切成 700 个小图，也就是 700 个 patch。模型每次看到的是一个 patch，并判断这个 patch 是 `normal/crack/repair/markline` 中的哪一类。

**标签文件会变成矩阵。**  
标签 `.txt` 文件里记录的是某些异常网格的位置。代码会先创建一个全 0 的 `20 x 35` 矩阵，默认所有格子都是 `normal`，再把裂缝、修补、标线位置填成 `1/2/3`。

**训练本质是反复做三件事。**  
模型先预测一批 patch 的类别分数，Loss 计算预测和真实标签差多少，Optimizer 根据这个差距调整模型参数。这个过程重复很多 batch、很多 epoch。

**提交文件要拼回整图格式。**  
预测阶段仍然逐 patch 预测，但最终必须把每张测试图的 700 个预测值放回提交模板的 700 个网格列中。

## 3. 深度学习关键组件在代码哪里

| 概念 | 代码位置 | 在本项目中的含义 |
| --- | --- | --- |
| Dataset | `src/dataset.py:43` 的 `GridPatchDataset` | 定义“一个样本如何读取”。这里一个样本是某张图片中的一个网格 patch。 |
| Dataset 展开样本 | `src/dataset.py:92` 到 `src/dataset.py:102` | 把每张图片展开成 700 个 `(image_path, label_path, row, col, column_name)` 样本。 |
| Dataset 取样 | `src/dataset.py:155` 到 `src/dataset.py:181` | `__getitem__` 读取图片、裁剪 patch、做 transform，并返回图片 tensor、标签和元信息。 |
| DataLoader | `src/train.py:336` 到 `src/train.py:351` | 把 Dataset 的单个样本打包成 batch，训练和验证时批量喂给模型。 |
| 预测 DataLoader | `src/predict.py:171` 到 `src/predict.py:178` | 测试阶段也批量读取 patch，但没有真实标签。 |
| Model | `src/model.py:9` 的 `build_model`，以及 `src/train.py:353` 到 `src/train.py:355` | 使用 ResNet18，并把最后分类层改成输出 4 个类别。 |
| Loss | `src/train.py:357` 到 `src/train.py:358` | `nn.CrossEntropyLoss`，多分类任务常用损失函数。 |
| Optimizer | `src/train.py:359` 到 `src/train.py:360` | `torch.optim.AdamW`，负责根据梯度更新模型参数。 |
| Metric | `src/train.py:168` 到 `src/train.py:217` | 验证时计算 `accuracy`、`macro_f1`、每类 precision/recall/f1。 |
| Epoch | `src/train.py:378` 到 `src/train.py:388` | `for epoch in range(...)` 控制训练轮数；每轮训练一次、验证一次。 |
| Checkpoint | `src/train.py:261` 到 `src/train.py:280`，以及 `src/train.py:393` 到 `src/train.py:399` | 保存模型参数、优化器状态、当前 epoch 和最佳 macro-F1。预测时读取 `best_model.pth`。 |

## 4. 从读取图片到生成提交文件的完整流程

### 第一步：划分训练集和验证集

运行入口是 `src/split_train_val.py`。

```bash
python3 -m src.split_train_val \
  --images train/images \
  --labels train/labels \
  --out-dir outputs/splits \
  --val-ratio 0.2 \
  --seed 20260410
```

这个脚本做了几件事：

1. 在 `train/images/` 中找到所有图片。
2. 检查每张图片在 `train/labels/` 中是否有同名标签文件。
3. 按图片级别随机划分训练集和验证集。
4. 写出 `outputs/splits/train_images.txt` 和 `outputs/splits/val_images.txt`。
5. 解析标签，统计训练/验证 split 中四个类别的网格数量。

注意这里是“图片级别”划分，不是“patch 级别”划分。也就是说，同一张图片切出来的 700 个 patch 不会一部分进训练、一部分进验证，这样验证结果更干净。

### 第二步：Dataset 读取图片和标签

训练入口 `src/train.py` 会创建两个 Dataset：

```python
train_dataset = GridPatchDataset(...)
val_dataset = GridPatchDataset(...)
```

位置在 `src/train.py:300` 到 `src/train.py:317`。

`GridPatchDataset` 的核心逻辑在 `src/dataset.py`：

1. 读取训练/验证图片名单。
2. 对每张图片生成 700 个网格样本。
3. 当 DataLoader 需要某个样本时，`__getitem__` 才真正打开图片。
4. 根据 `row` 和 `col` 调用 `crop_cell` 裁出一个网格 patch。
5. 对 patch 做 transform：resize、转 tensor、归一化。
6. 读取同一张图的标签矩阵，取出当前网格的类别编号。

标签解析发生在 `src/label_parser.py` 的 `parse_label_file`。它会把 `.txt` 标签转换成形状为 `(20, 35)` 的矩阵。矩阵里的每个数字就是一个网格的类别。

网格裁剪发生在 `src/grid_utils.py`：

- `get_cell_box(...)` 计算某个网格在原图上的像素范围。
- `crop_cell(...)` 根据这个范围裁出 patch。
- `expand=0.15` 表示裁剪时向四周额外扩一点区域，让模型看到网格边缘附近的信息。

### 第三步：DataLoader 打包 batch

Dataset 一次只知道怎么取“一个样本”。DataLoader 会把多个样本合成一个 batch，例如 `batch_size=64` 时，一次给模型 64 个 patch。

训练 DataLoader 在 `src/train.py:336` 到 `src/train.py:344`。

验证 DataLoader 在 `src/train.py:345` 到 `src/train.py:351`。

训练 DataLoader 还可能使用 `WeightedRandomSampler`。它的位置在 `src/train.py:327`。因为正常路面通常远多于裂缝、修补、标线，采样器会提高少数类被抽到的机会，避免模型只学会预测 `normal`。

### 第四步：构建模型

模型由 `src/model.py` 的 `build_model` 创建。当前只实现了 `resnet18`。

ResNet18 原本用于 ImageNet 1000 类分类。本项目只有 4 类，所以代码在 `src/model.py:43` 到 `src/model.py:45` 把最后的全连接层替换为：

```python
model.fc = nn.Linear(in_features, num_classes)
```

这样模型输入一张 patch 后，会输出 4 个分数。分数最高的类别就是模型预测结果。

### 第五步：训练一个 batch

训练一个 batch 的核心代码在 `src/train.py:147` 到 `src/train.py:158`。

流程是：

1. `images, labels, _` 从 DataLoader 中取出一批 patch 和真实标签。
2. `logits = model(images)`：模型预测每个 patch 的 4 类分数。
3. `loss = criterion(logits, labels)`：Loss 计算预测和真实标签的差距。
4. `loss.backward()`：反向传播，计算每个参数应该如何调整。
5. `optimizer.step()`：Optimizer 真正更新模型参数。

这个项目使用的 Loss 是 `CrossEntropyLoss`，位置在 `src/train.py:357` 到 `src/train.py:358`。

这个项目使用的 Optimizer 是 `AdamW`，位置在 `src/train.py:359` 到 `src/train.py:360`。

### 第六步：完成一个 epoch 并验证

Epoch 可以理解为“一轮训练”。如果 `--epochs 8`，模型会重复训练 8 轮。

循环位置在 `src/train.py:378` 到 `src/train.py:388`：

1. `train_one_epoch(...)` 训练一轮。
2. `evaluate(...)` 在验证集上评估。
3. `print_metrics(...)` 打印验证指标。

验证指标包括：

- `accuracy`：整体预测准确率。
- `macro_f1`：四个类别 F1 的平均值。比赛更关注它，因为它不会让数量很多的 `normal` 类完全主导分数。
- 每个类别的 `precision`、`recall`、`f1`、`support`。

### 第七步：保存 checkpoint

每个 epoch 结束后，训练脚本会保存模型：

- `best_model.pth`：当前验证 `macro_f1` 最好的模型。
- `last_model.pth`：最后一个 epoch 的模型。

保存函数是 `src/train.py:261` 到 `src/train.py:280` 的 `save_checkpoint`。

保存调用在 `src/train.py:393` 到 `src/train.py:399`。

checkpoint 里面不只是模型参数，还包括：

- 当前 `epoch`
- `model_state_dict`
- `optimizer_state_dict`
- `best_macro_f1`
- `model_name`
- `num_classes`
- 训练配置 `config`

### 第八步：用 best checkpoint 预测测试集

预测入口是 `src/predict.py`。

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

预测脚本先读取提交模板，确保列名是 `image_name, row_1_col_1, ..., row_20_col_35`。然后按模板里的图片顺序创建 test 模式的 `GridPatchDataset`。

test 模式和 train 模式的区别是：

- train 模式返回 `(image_tensor, label, meta)`。
- test 模式返回 `(image_tensor, meta)`，因为测试集没有真实标签。

模型加载发生在 `src/predict.py:64` 到 `src/predict.py:79`。它读取 checkpoint，把参数加载回 ResNet18。

预测发生在 `src/predict.py:92` 到 `src/predict.py:116`：

1. DataLoader 批量取出测试 patch。
2. `logits = model(images)` 得到 4 类分数。
3. `torch.argmax(logits, dim=1)` 得到预测类别编号。
4. 根据 `image_name` 和 `column_name` 把预测值填入 `values` 矩阵。

### 第九步：生成并校验提交 CSV

`src/predict.py:189` 到 `src/predict.py:197` 会把 `values` 变成 DataFrame，并写出 CSV。

写出前会调用 `validate_submission(...)`，位置在 `src/predict.py:119` 到 `src/predict.py:140`。它会检查：

- 提交文件 shape 是否和模板一致。
- 列名是否和模板完全一致。
- `image_name` 顺序是否和模板一致。
- 是否有 NaN。
- 每张图是否都有 700 个预测。
- 预测值是否都在 `{0, 1, 2, 3}` 范围内。

最终输出是：

```text
outputs/submission_phase_a.csv
```

## 5. 推荐运行顺序

如果从零开始跑 baseline，可以按这个顺序：

```bash
python3 -m src.split_train_val \
  --images train/images \
  --labels train/labels \
  --out-dir outputs/splits \
  --val-ratio 0.2 \
  --seed 20260410
```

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

如果预训练权重下载失败，可以去掉 `--pretrained`。

```bash
python3 -m src.evaluate_val \
  --images train/images \
  --labels train/labels \
  --val-list outputs/splits/val_images.txt \
  --checkpoint outputs/exp_resnet18/best_model.pth \
  --out-dir outputs/exp_resnet18
```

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

## 6. 已加中文注释的位置

本次没有重构代码，只在关键路径加了少量中文注释，方便初学者顺着源码读：

| 文件 | 注释内容 |
| --- | --- |
| `src/dataset.py` | 说明 Dataset 如何把一张图展开成 700 个 patch、如何缓存标签矩阵、如何裁剪 patch。 |
| `src/train.py` | 说明 Epoch、Model 前向传播、Loss、反向传播、Optimizer、Metric、DataLoader、Checkpoint。 |
| `src/model.py` | 说明为什么要把 ResNet18 的最后一层改成 4 类输出。 |
| `src/predict.py` | 说明预测 DataLoader 和提交矩阵 `values` 如何按模板顺序填充。 |

## 7. 读代码的小建议

建议先按这个顺序读源码：

1. `src/config.py`：先知道图片尺寸、网格大小和类别。
2. `src/label_parser.py`：理解标签文件如何变成 `20 x 35` 矩阵。
3. `src/grid_utils.py`：理解网格如何对应到原图像素。
4. `src/dataset.py`：理解一张图如何变成 700 个训练样本。
5. `src/model.py`：理解模型输出为什么是 4 个类别分数。
6. `src/train.py`：理解训练循环、验证指标和 checkpoint。
7. `src/predict.py`：理解如何生成最终提交文件。

初学时不需要一次看懂所有 PyTorch 细节。先抓住主线：**图片切网格 -> 网格变 tensor -> 模型预测 4 类 -> loss 更新模型 -> 验证挑最好模型 -> 测试集预测 -> 拼成提交 CSV**。
