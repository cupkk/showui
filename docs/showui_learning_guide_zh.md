# ShowUI 复现与面试学习指南

本文档面向多模态大模型 / GUI Agent / Vision-Language-Action 实习准备。目标不是重写 ShowUI，而是基于官方源码完成复现、读懂关键实现，并能在面试中把项目动机、技术路线、代码细节和可改进方向讲清楚。

## 1. 项目一句话

ShowUI 是基于 Qwen2-VL-2B 的轻量级 GUI 视觉智能体模型。它输入屏幕截图、任务指令和可选历史动作，输出可执行动作或点击坐标，例如 `[0.49, 0.42]` 或 `{'action': 'CLICK', 'value': None, 'position': [0.49, 0.42]}`。

论文：`ShowUI: One Vision-Language-Action Model for GUI Visual Agent`

本地论文文件：

- `papers/2411.17465.pdf`
- `papers/2411.17465.txt`

官方源码入口：

- `README.md`
- `QUICK_START.md`
- `TRAIN.md`
- `GRADIO.md`

## 2. 你需要先理解的三个核心概念

### 2.1 GUI Grounding

问题形式：

> 给一张截图和一个元素描述，让模型输出这个元素的点击坐标。

示例：

```text
输入：截图 + "Search button"
输出：[0.72, 0.18]
```

代码位置：

- `app.py`
- `api.py`
- `data/dset_shared_grounding.py`
- `data/template/shared_grounding.py`
- `main/eval_screenspot.py`

面试讲法：

> Grounding 是 GUI Agent 的基础能力。模型必须把自然语言中的 UI 元素描述映射到截图中的相对坐标。ShowUI 用归一化坐标 `[x, y]` 表示点击点，评测时只要预测点落在真实 bbox 内，就算成功。

### 2.2 GUI Navigation

问题形式：

> 给任务、当前截图和历史动作，让模型预测下一步操作。

示例：

```python
{'action': 'INPUT', 'value': 'weather for New York city', 'position': [0.49, 0.42]}
```

代码位置：

- `data/dset_shared_navigation.py`
- `data/template/shared_navigation.py`
- `main/eval_aitw.py`
- `main/eval_mind2web.py`

面试讲法：

> Navigation 比 grounding 更接近真实 GUI Agent。模型不只是定位一个元素，还要理解任务目标、当前状态和历史轨迹，然后输出结构化动作。ShowUI 把动作空间写进 prompt，并统一成字典格式，方便跨 web、phone、desktop 等场景训练。

### 2.3 UI-Guided Visual Token Selection

问题背景：

GUI 截图分辨率高，视觉 token 很多。普通 self-attention 对所有 token 做计算，成本高。UI 截图又有大量空白区域、纯色背景、重复 patch，所以可以跳过一部分冗余视觉 token。

论文思路：

1. 把截图切成视觉 patch。
2. 把相邻且 RGB/patch 差异很小的 patch 连成同一个 UI component。
3. 每个 component 内只保留一部分代表 token。
4. 文本 token 全部保留。
5. 在部分 decoder layer 中只对保留 token 做 attention/MLP。

代码位置：

- `model/showui/image_processing_showui.py`
- `model/showui/processing_showui.py`
- `model/showui/utils.py`
- `model/showui/modeling_showui.py`

面试讲法：

> ShowUI 没有依赖 OCR 或 HTML tree，而是从截图视觉 patch 出发构建 UI graph。它利用 UI 图像的结构化和重复性，把冗余视觉 token 在部分 Transformer 层中跳过，从而降低训练开销。和 token merging 不同，它不是把 token 合成一个，而是保留 component 内的代表 token，并保持原序列位置，尽量减少位置信息损失。

## 3. 复现路线

建议按难度从低到高执行。

### 路线 A：远程 API 复现

适合没有 GPU 的阶段，先跑通最小闭环。

入口：

```bash
python api.py
```

关键文件：

- `api.py`

注意：

- 它通过 Hugging Face Spaces 的 Gradio Client 调用线上模型。
- 不会在本地加载 ShowUI-2B 权重。
- 适合验证“截图 + 文本 -> 坐标”的输出形式。

你需要能讲清楚：

> `api.py` 是 client 层，只负责把图片和 prompt 发到在线 demo，并把返回的归一化坐标转成像素坐标。它不是核心模型实现。

### 路线 B：本地 Gradio 推理

入口：

```bash
pip install -r requirements.txt
python app.py
```

关键文件：

- `app.py`
- `GRADIO.md`

注意：

- `app.py` 会下载 `showlab/ShowUI-2B` 权重。
- 本地运行通常需要 CUDA GPU。
- Windows 上直接跑大模型可能遇到 `bitsandbytes`、CUDA、显存不足等问题。

你需要能讲清楚：

> `app.py` 使用 Qwen2-VL 的 processor 构造多模态输入，把 `<|image_pad|>` 展开成视觉 token，再调用 `model.generate` 生成坐标字符串。

### 路线 C：训练 / 微调复现

入口：

```bash
deepspeed --include localhost:1 --master_port 5678 train.py \
  --model_id='showlab/ShowUI-2B' \
  --version='showlab/ShowUI-2B' \
  --dataset_dir=$_DATA_DIR \
  --log_base_dir=$_SAVE_DIR \
  --train_dataset="showui-desktop" \
  --train_json="hf_train" \
  --val_dataset="screenspot" \
  --precision="bf16" \
  --lora_r=32 \
  --lora_alpha=64 \
  --ds_zero="zero2" \
  --gradient_checkpointing \
  --lm_skip_ratio=0.5 \
  --lm_skip_layer='[1,28,0]'
```

关键文件：

- `TRAIN.md`
- `train.py`
- `main/trainer.py`
- `data/dataset.py`
- `data/dset_shared_grounding.py`
- `data/dset_shared_navigation.py`
- `ds_configs/`

注意：

- 完整训练偏 Linux/CUDA/多卡生态。
- Windows 本地优先做源码理解和小规模推理，不建议一开始硬跑完整训练。
- LoRA 默认主要挂在语言模型 Linear 层，视觉 encoder 通常冻结。

你需要能讲清楚：

> ShowUI 训练本质是多模态 SFT。数据集把 GUI 样本转成 Qwen chat prompt，再把答案 token 拼到 assistant 侧。labels 中 prompt 部分为 `-100`，只有答案部分计算 loss。

## 4. 源码阅读顺序

### 第 1 轮：跑通入口

1. `README.md`
2. `QUICK_START.md`
3. `GRADIO.md`
4. `api.py`
5. `app.py`

目标：

- 看懂输入输出格式。
- 明白 grounding 与 navigation 的区别。
- 知道坐标为什么是 `[0, 1]` 归一化坐标。

### 第 2 轮：看懂数据怎么进模型

1. `data/template/shared_grounding.py`
2. `data/template/shared_navigation.py`
3. `data/template/utils.py`
4. `data/dset_shared_grounding.py`
5. `data/dset_shared_navigation.py`
6. `data/dataset.py`

目标：

- 看懂样本如何变成 messages。
- 看懂 `processor.apply_chat_template` 的作用。
- 看懂 labels 里为什么 prompt 是 `-100`。
- 看懂混合数据集 `HybridDataset` 如何按比例采样。

### 第 3 轮：看懂 ShowUI 的核心改动

1. `model/showui/image_processing_showui.py`
2. `model/showui/processing_showui.py`
3. `model/showui/utils.py`
4. `model/showui/modeling_showui.py`

目标：

- 看懂 UI graph 如何从 patch 差异构造。
- 看懂 `patch_assign`、`patch_pos`、`select_mask` 的含义。
- 看懂 decoder layer 如何只计算被选中的 token。
- 看懂 generation 时为什么只有 prefill 阶段使用 `patch_pos/select_mask`。

### 第 4 轮：训练和评测

1. `train.py`
2. `main/trainer.py`
3. `main/eval_screenspot.py`
4. `main/eval_aitw.py`
5. `main/eval_mind2web.py`
6. `merge_weight.py`

目标：

- 看懂 DeepSpeed 接管 backward/step。
- 看懂 LoRA target module 如何选择。
- 看懂 ScreenSpot 的点落框内成功率。
- 看懂 AITW/Mind2Web 的 navigation 指标。

## 5. 关键变量速查

`input_ids`

模型看到的 token 序列，包括文本 token 和展开后的视觉占位 token。

`pixel_values`

processor 切好的视觉 patch，不是原始图片张量。

`image_grid_thw`

视觉 token 的时间、高、宽网格信息，Qwen2-VL 用它还原视觉 patch 布局。

`patch_assign`

每个视觉 patch 属于哪个 UI component。

`patch_assign_len`

每张图有多少 UI component。

`patch_pos`

与完整 `input_ids` 对齐的序列。文本 token 为 `-1`，视觉 token 为所属 component id。

`select_mask`

与完整 token 序列对齐的布尔 mask。`True` 表示该 token 在当前 UI-guided layer 中参与计算。

`labels`

训练目标。prompt 部分是 `-100`，答案部分是真实 token id。

## 6. 面试高频问答

### Q1：ShowUI 和普通 VLM 有什么不同？

普通 VLM 偏图文问答，ShowUI 面向 GUI Agent，输出不是自然语言解释，而是坐标或可执行动作。它还针对高分辨率 UI 截图做了 UI-guided token selection，减少冗余视觉 token 计算。

### Q2：为什么 GUI 截图适合 token selection？

GUI 截图通常有大量纯色背景、重复布局和规则组件。相邻 patch 的像素差异可以反映冗余区域。同一个 UI component 内的多个 patch 不一定都需要在每层 Transformer 中完整计算。

### Q3：ShowUI 如何构建 UI graph？

在 `ShowUIImageProcessor` 中，图像先被切成 patch。相邻 patch 如果 L2 差异小于阈值，就用并查集合并成同一个连通 component。最后得到每个 patch 的 component id，也就是 `patch_assign`。

### Q4：为什么不直接 token merging？

Merging 会把多个 token 合成一个，可能损失局部位置和小元素细节。ShowUI 是 selection：同一个 component 内选择部分 token 参与某些层计算，未选中的 token 仍保留在序列中，只是在这些层跳过更新。

### Q5：训练时 loss 是怎么计算的？

`data/template/utils.py` 中的 `batch_add_answer` 会把答案拼到 prompt 后面，并构造 labels。prompt 位置全部设为 `-100`，只在 assistant 答案 token 上计算语言模型 loss。

### Q6：grounding 怎么评测？

ScreenSpot 评测中，模型输出 `[x, y]`。代码把真实 bbox 转成归一化 `[x1, y1, x2, y2]`，如果预测点落在 bbox 内，样本成功。

### Q7：navigation 怎么评测？

Mind2Web 主要看操作类型、元素命中、step success、episode success。AITW 会进一步检查点击/滑动/输入等动作是否和参考动作匹配。

### Q8：ShowUI 项目中哪些地方最值得写进简历？

可以写：

- 复现 ShowUI GUI 视觉智能体，完成论文、推理、训练和评测源码拆解。
- 分析 Qwen2-VL 到 ShowUI 的改动链路，包括 UI graph 构造、视觉 token selection、processor 对齐逻辑和 decoder 层跳算机制。
- 梳理 grounding/navigation 数据构造和 SFT labels 生成流程，理解 GUI Agent 的结构化动作建模。
- 基于官方源码补充中文注释和学习文档，形成可复现实验和面试讲解材料。

## 7. 可写进简历的项目表述

简洁版：

> 复现并深入分析 ShowUI 多模态 GUI Agent 项目，基于 Qwen2-VL-2B 实现截图理解、UI grounding 与 navigation 动作生成；重点拆解 UI-guided visual token selection、Qwen chat template 数据构造、LoRA/DeepSpeed 微调流程及 ScreenSpot/AITW/Mind2Web 评测逻辑。

偏工程版：

> 基于官方 ShowUI 源码完成 GUI 视觉智能体复现与源码注释，梳理从截图输入、processor 视觉 token 展开、UI graph 构建、patch-level token selection 到结构化动作生成的完整链路；整理 grounding/navigation 数据集适配、SFT labels mask、LoRA 微调和评测脚本，沉淀中文学习文档用于项目交接与面试说明。

偏研究版：

> 研究 ShowUI 中面向 GUI 截图的高效视觉建模方法，分析其通过 RGB patch 连通图识别冗余 UI 区域，并在 Transformer decoder 层进行 token selection 的实现细节；对比 grounding 与 navigation 两类 GUI Agent 任务的数据形式、动作空间和评价指标，形成可复现实验路线。

## 8. 当前复现建议

当前机器是 Windows 环境。建议先做：

1. 读 `docs/showui_learning_guide_zh.md`。
2. 读已经加中文注释的源码。
3. 用 `api.py` 跑远程 demo。
4. 如果有 CUDA GPU，再尝试 `app.py` 本地 Gradio。
5. 训练先读 `TRAIN.md` 和 `train.py`，不要一开始在 Windows 上硬跑完整 DeepSpeed 训练。

后续如果要真正做简历项目升级，可以再加：

- 小样本自定义 GUI grounding 数据集。
- 将 ShowUI 输出动作接入 Playwright 或桌面自动化。
- 对 UI-guided token selection 做 ablation，例如不同 `uimask_ratio` 的速度/准确率影响。
- 用本地截图构建一个“任务 -> 动作 -> 执行 -> 新截图”的闭环 demo。
