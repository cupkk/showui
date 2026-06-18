# ShowUI 复现与源码理解研究进度

## 总体研究进度

### 项目目标

本项目用于准备多模态大模型 / GUI Agent / Vision-Language-Action 方向实习面试。当前目标不是重新造轮子，而是先基于官方 `showlab/ShowUI` 源码完成复现，理解其代码结构、训练 / 推理流程、底层原理，并把关键代码补充详细中文注释，方便新手阅读和应对面试追问。

### 研究方向

1. 先复现官方项目：拉取官方源码、下载论文、确认推理 / 训练入口。
2. 再拆解源码：重点理解模型结构、processor、UI-guided token selection、数据集、训练器、评测脚本、Gradio / API 推理入口。
3. 最后沉淀为简历项目表达：能讲清楚项目动机、技术路线、关键模块、复现过程、遇到的问题和可扩展方向。

### 已完成工作

- 本地目录：`D:\github\showui`。
- 原目录只有 `.git`，没有实际源码。
- 原远端为 `https://github.com/cupkk/showui.git`，与用户指定项目不一致。
- 已将 `origin` 改为官方仓库：`https://github.com/showlab/ShowUI.git`。
- 已执行 `git fetch origin` 并切换到 `origin/main` 对应的本地 `main` 分支。
- 已下载论文 PDF 到：`D:\github\showui\papers\2411.17465.pdf`。

### 当前关键发现

- README 指向论文：`ShowUI: One Vision-Language-Action Model for GUI Visual Agent`，arXiv ID 为 `2411.17465`。
- 项目定位：开源、端到端、轻量级 Vision-Language-Action 模型，用于 GUI Agent / Computer Use。
- 顶层入口包括：
  - `app.py`：本地 Gradio 交互界面。
  - `api.py`：通过 Hugging Face Gradio Client 调用在线 demo。
  - `train.py`：训练入口。
  - `merge_weight.py`：LoRA / adapter 权重合并相关工具。
  - `QUICK_START.md`：本地推理快速开始。
  - `TRAIN.md`：训练说明。
- 主要源码目录包括：
  - `model/showui/`：ShowUI 自定义模型、processor、图像处理、配置。
  - `model/qwen2_vl/` 和 `model/qwen2_5_vl/`：Qwen-VL 相关实现。
  - `data/`：训练 / 评测数据集封装和 prompt 模板。
  - `main/`：训练器、评测脚本、任务 evaluator。
  - `prepare/`：数据准备与 Hugging Face 数据转换脚本。

### 当前阻塞 / 风险

- 依赖较重，包含 `deepspeed`、`bitsandbytes`、`vllm`、`transformers>=4.47.0`，在 Windows 本地直接完整训练或 vLLM 推理可能受 CUDA / Linux 生态限制。
- 模型权重在 Hugging Face / ModelScope，后续若要本地推理需要确认显存、网络和下载路径。
- README 中文显示存在编码乱码，不影响代码运行，但后续文档阅读要结合英文原文和论文。

### 下一步

1. 系统阅读 README、QUICK_START、TRAIN、GRADIO 和关键源码。
2. 先建立“项目结构地图”和“复现路径”：在线 API、Gradio、本地模型推理、训练 / 微调。
3. 选出最值得加中文注释的核心文件，优先注释：
   - `app.py`
   - `api.py`
   - `train.py`
   - `data/dataset.py`
   - `model/showui/modeling_showui.py`
   - `model/showui/processing_showui.py`
   - `model/showui/image_processing_showui.py`
   - `model/showui/utils.py`
4. 给用户输出面试导向的项目拆解和学习路线。

## 2026-06-17 更新

### 操作记录

- 使用 `git remote set-url origin https://github.com/showlab/ShowUI.git` 将远端改为官方仓库。
- 使用 `git fetch origin` 获取官方 `main` 分支。
- 使用 `git switch -C main origin/main` 将本地分支重置为官方 main。
- 使用 arXiv 工具下载论文 `2411.17465` 到 `papers/2411.17465.pdf`。
- 初步读取了 `README.md`、`requirements.txt` 和项目文件树。

### 决策

- 当前阶段优先“复现 + 理解 + 注释”，不做大规模重构。
- 中文注释只加在关键源码路径，避免污染第三方基础模型实现过多文件。
- 对 Qwen2 / Qwen2.5-VL 原始建模文件，先以阅读和总结为主，只有当 ShowUI 的修改点不清楚时才补注释。

### 下一位 agent 交接

进入新窗口后请先阅读本文档，再从 `QUICK_START.md`、`TRAIN.md`、`app.py`、`train.py`、`model/showui/` 和 `data/` 继续。不要重新拉仓库；当前 `D:\github\showui` 已是官方 `showlab/ShowUI` 的 `main` 分支源码。

## 2026-06-17 补充更新：源码注释、学习指南与验证

### 操作记录

- 继续阅读官方文档：`README.md`、`QUICK_START.md`、`TRAIN.md`、`GRADIO.md`。
- 阅读论文抽取文本 `papers/2411.17465.txt`，确认论文主线包括：
  - UI-Guided Visual Token Selection。
  - Interleaved Vision-Language-Action Streaming。
  - 小规模高质量 GUI instruction-following 数据集。
- 新增中文学习指南：`docs/showui_learning_guide_zh.md`。
- 为关键源码补充中文注释，覆盖以下路径：
  - `api.py`：远程 Hugging Face Spaces API 调用、归一化坐标解析。
  - `app.py`：本地 Gradio 推理、Qwen2-VL chat template、生成坐标。
  - `train.py`：分布式初始化、processor 参数、LoRA、数据集构造。
  - `main/trainer.py`：DeepSpeed 训练循环、视觉 patch 精度、ShowUI 额外字段。
  - `main/eval_screenspot.py`：ScreenSpot bbox 转换、点落框内评测。
  - `data/dataset.py`：collate、混合数据集采样、ShowUI mask 字段透传。
  - `data/dset_shared_grounding.py`：grounding 数据流、随机裁剪、多轮样本、labels 构造。
  - `data/dset_shared_navigation.py`：navigation 动作字典、历史轨迹、多模态输入。
  - `data/template/shared_grounding.py`：grounding prompt 模板。
  - `data/template/shared_navigation.py`：navigation prompt 与 action space。
  - `data/template/utils.py`：SFT labels 构造，prompt 置为 `-100`。
  - `model/showui/image_processing_showui.py`：UI graph、并查集、patch assignment。
  - `model/showui/processing_showui.py`：image token 展开、`patch_pos` 和 `select_mask` 对齐。
  - `model/showui/utils.py`：`get_select_mask` 的 token 保留逻辑。
  - `model/showui/modeling_showui.py`：decoder 层 UI-guided token selection、generation prefill mask。
- 发现并修复一个轻量问题：`api.py` 中 `extract_norm_point` 使用 `np.ndarray` 判断但原文件没有导入 `numpy`，已补充 `import numpy as np`。

### 验证结果

- 执行 `git diff --check`，无空白错误。
- 执行 `python -m compileall api.py app.py train.py data main model\showui`，语法编译通过。
- `compileall` 生成的 `__pycache__` 缓存目录已清理，共删除 5 个缓存目录。

### 关键理解结论

- ShowUI 的最小复现优先从 `api.py` 开始，因为它不需要本地 GPU，只调用线上 Gradio Space。
- 本地 Gradio 路径是 `app.py`，会下载 `showlab/ShowUI-2B` 权重，通常需要 CUDA GPU。
- 训练入口是 `train.py`，完整训练依赖 DeepSpeed、LoRA、数据集和 GPU 环境，在 Windows 上不建议作为第一步。
- ShowUI 相对 Qwen2-VL 的关键增量不是简单 prompt engineering，而是：
  1. 在 image processor 阶段构造 UI graph。
  2. 在 processor 阶段把 UI component id 对齐到完整 token 序列。
  3. 在 decoder layer 阶段只更新选中的 token。
  4. 用 grounding/navigation 数据把输出统一为坐标或结构化动作。

### 当前阻塞 / 风险

- 尚未实际运行 `api.py` 或 `app.py` 推理，因为完整本地模型下载和在线 API 调用可能依赖网络、显存或 Hugging Face Space 状态。
- 未运行训练或评测脚本，因为需要准备外部数据集和 CUDA/DeepSpeed 环境。
- `model/showui/modeling_showui.py` 中当 `select_mask is None` 时会引用 `self.layer_skip_rand`，而初始化处相关字段在原始代码中存在注释痕迹；当前默认 `uimask_pre=True` 会预先传入 `select_mask`，所以没有改动该逻辑，但后续若关闭 `uimask_pre` 需要重点验证。

### 下一步建议

1. 按 `docs/showui_learning_guide_zh.md` 的阅读顺序学习源码。
2. 优先运行 `python api.py` 验证远程 demo 闭环。
3. 如果有合适 GPU，再运行 `python app.py` 做本地 Gradio 推理。
4. 准备一个小型自定义截图数据集，尝试把 grounding prompt 和输出坐标跑通。
5. 面试准备重点掌握：VLA、GUI grounding、navigation action space、Qwen2-VL processor、UI graph、token selection、SFT labels mask、ScreenSpot 指标。

## 2026-06-17 补充更新：从复现目标调整为面试掌握目标

### 用户新要求

用户明确表示当前阶段“不需要真正复现”，真正目标是：

- 理解 ShowUI 整体流程，并整理为文档。
- 理解底层原理，包括代码怎么写、代码逻辑和数学原理。
- 后续由 agent 模拟面试官进行面试，并给出浅显易懂的标准答案。
- 列出该项目需要掌握的知识点、理论和八股文。
- 多绘图、多可视化，让用户能清楚理解。
- 最后整理出可放进简历的项目描述，格式为“任务背景 -> 方法/实现 -> 实验结果/产出”。

### 本次新增产出

- 新增 `docs/showui_mastery_manual_zh.md`：
  - 项目定位。
  - 整体流程图。
  - 源码文件分工图。
  - Grounding / Navigation 数据流。
  - Qwen2-VL 到 ShowUI 的 processor 链路。
  - UI-guided visual token selection 的代码逻辑和数学解释。
  - `patch_assign`、`patch_pos`、`select_mask` 三件套解释。
  - Self-attention 复杂度、token selection vs token merging、归一化坐标等底层原理。
  - 训练流程、评测流程。
  - 分层模拟面试问答。
  - “任务背景 -> 方法/实现 -> 实验结果/产出”三种简历版本。
- 新增 `docs/showui_interview_qa_bank_zh.md`：
  - 40 个面试题。
  - 每题包含“短答案”和“展开答案”。
  - 覆盖项目总览、GUI Agent、多模态输入、UI-guided token selection、数学原理、训练、评测、工程风险和简历追问。

### 决策

- 后续不再把“运行环境、下载大模型、真实训练”作为主线，除非用户明确要求。
- 主线改为“能讲清楚项目、能回答面试追问、能写进简历”。
- 图示优先采用 Mermaid，便于在 Markdown 中持续维护和后续追加。

### 下一步建议

1. 用户先阅读 `docs/showui_mastery_manual_zh.md` 的第 1-6 节，建立整体图景。
2. 再刷 `docs/showui_interview_qa_bank_zh.md`，优先掌握短答案。
3. 下一轮可以开始模拟面试：
   - agent 先作为面试官连续提问。
   - 用户回答后，agent 批改并给出更好的答案。
   - 对答不出来的问题，回到手册对应章节补课。
