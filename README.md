# Stage_06_RiSID

使用 RiSID 的五类标注训练语义分割模型。输入是 RGB 原图，标签是像素值为 `0–5` 的单通道 PNG，`0` 表示背景。

## 准备数据

把 `config.yaml` 的 `dataset.root` 指向同时包含 `images` 和 `masks_5cat` 的目录。每张 `images` 下的原图对应 `masks_5cat` 下同名的 PNG，原图和标签均为 `1024×1024`。`masks_5cat` 由 `annotations_5cat.json` 解码生成。 [RiSID 数据集](https://zenodo.org/records/16927238)

默认根据 RiSID 的原始文件名按视频分组，验证目标比例为 20%。读取时，每张原图和标签同步切成 `4×4` 个互不重叠的 `256×256` 块。训练时同步随机水平翻转，验证使用原方向。图像转为 `[0, 1]` 的 RGB 张量，标签保留整数类别编号。训练使用加权交叉熵，`background_weight` 控制背景像素的权重。

## 训练

在已安装与设备匹配的 PyTorch 环境中运行。默认自动选择 CUDA 或 CPU，CUDA 启用混合精度。

```powershell
python -m pip install -r requirements.txt
python -m train --model base01
python -m train --root 数据集根目录位置
```

指定 `--model base02` 可训练另一个已注册模型。`batch_size` 是每次参数更新使用的切块数量，`images_per_load` 是每次加载的原图数量。显存不足时可以调小 `batch_size`。

每次训练结果保存在 `runs/` 的独立目录。`metrics.csv` 记录每轮损失、像素准确率、mIoU、前景指标和各类 IoU。验证指标先累计整个验证集的像素。类别均值只统计标签或预测中出现的类别，前景均值进一步限于类别 `1–5`。`split.json` 记录原图分组结果。`best.pt` 按验证集前景 mIoU 选出，`last.pt` 保存最后一轮，模型参数位于 `model_state_dict`。
