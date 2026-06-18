# ShowUI 项目掌握手册：流程、源码、原理、面试与简历

> 使用方式：这份文档不是复现日志，而是面试准备手册。你要做到能不看源码讲清楚整体流程，看源码能指出关键函数，被追问数学原理时能用简单公式解释。

## 0. 你在简历里要讲的项目定位

ShowUI 是一个面向 GUI Agent 的多模态大模型项目。它基于 Qwen2-VL-2B，把“屏幕截图 + 用户指令 + 可选历史动作”建模成 Vision-Language-Action 输入，然后输出 GUI 操作，例如点击坐标、输入文本、滚动、选择等动作。

一句话版本：

> 我参与了一个 GUI 视觉智能体项目，核心工作是基于 Qwen2-VL-2B 进行 GUI grounding 和 navigation 能力构建，重点理解并整理了截图视觉 token 处理、UI-guided token selection、结构化动作生成、SFT 数据构造和评测链路。

## 1. 整体流程总览

### 1.1 从用户任务到模型输出

```mermaid
flowchart LR
    A["用户任务<br/>例如: 点击搜索按钮"] --> B["屏幕截图<br/>screenshot"]
    B --> C["Qwen2-VL / ShowUI Processor<br/>图像切 patch + 文本 token 化"]
    A --> C
    C --> D["多模态 token 序列<br/>文本 token + 视觉 token"]
    D --> E["ShowUI 模型<br/>Qwen2-VL-2B + UI-guided token selection"]
    E --> F["生成文本"]
    F --> G["解析为坐标或动作<br/>[x,y] / action dict"]
    G --> H["GUI 执行器<br/>点击/输入/滚动"]
```

你要能讲清：

- 输入不是单纯文字，而是截图和指令。
- 输出不是普通聊天回答，而是 GUI action。
- ShowUI 的关键价值是让 VLM 具备 GUI 操作能力。

### 1.2 两类核心任务

| 任务 | 输入 | 输出 | 典型数据 / 评测 | 你该怎么讲 |
|---|---|---|---|---|
| GUI Grounding | 截图 + 元素描述 | 点击点 `[x,y]` 或 bbox | ScreenSpot | 找到界面元素在哪里 |
| GUI Navigation | 任务 + 当前截图 + 历史动作 | 下一步动作字典 | AITW / Mind2Web / MiniWob | 决定下一步怎么操作 |

Grounding 是“找位置”，Navigation 是“做决策”。

## 2. 源码主线：一张图看懂文件分工

```mermaid
flowchart TB
    subgraph Entry["入口层"]
        API["api.py<br/>远程 Gradio API"]
        APP["app.py<br/>本地 Gradio 推理"]
        TRAIN["train.py<br/>训练主入口"]
    end

    subgraph Data["数据层"]
        TG["data/template/shared_grounding.py<br/>grounding prompt"]
        TN["data/template/shared_navigation.py<br/>navigation prompt"]
        TU["data/template/utils.py<br/>拼答案和 labels"]
        DG["data/dset_shared_grounding.py<br/>grounding dataset"]
        DN["data/dset_shared_navigation.py<br/>navigation dataset"]
        HD["data/dataset.py<br/>HybridDataset + collate"]
    end

    subgraph Processor["Processor 层"]
        IMG["model/showui/image_processing_showui.py<br/>UI graph + patch_assign"]
        PROC["model/showui/processing_showui.py<br/>patch_pos + select_mask"]
        UTIL["model/showui/utils.py<br/>get_select_mask"]
    end

    subgraph Model["模型层"]
        MOD["model/showui/modeling_showui.py<br/>decoder token selection"]
    end

    subgraph Eval["评测层"]
        ES["main/eval_screenspot.py<br/>point in bbox"]
        EA["main/eval_aitw.py<br/>mobile action match"]
        EM["main/eval_mind2web.py<br/>web action + element"]
    end

    TRAIN --> HD
    HD --> DG
    HD --> DN
    DG --> TG
    DN --> TN
    TG --> TU
    TN --> TU
    DG --> PROC
    DN --> PROC
    PROC --> IMG
    PROC --> UTIL
    PROC --> MOD
    MOD --> ES
    MOD --> EA
    MOD --> EM
    APP --> PROC
    APP --> MOD
    API --> APP
```

## 3. 数据是怎么变成训练样本的

### 3.1 Grounding 样本

原始数据大概长这样：

```python
sample = {
    "img_url": "xxx.png",
    "img_size": [1920, 1080],
    "element": [
        {
            "instruction": "Search button",
            "bbox": [x1, y1, x2, y2],
            "point": [x, y],
            "data_type": "icon"
        }
    ]
}
```

训练时转成：

```text
User:
Based on the screenshot..., give corresponding location.
<image>
Search button

Assistant:
[0.72, 0.18]
```

源码对应：

- `data/dset_shared_grounding.py:25`：`GroundingDataset`
- `data/template/shared_grounding.py`：构造 grounding prompt
- `data/template/utils.py:40`：`batch_add_answer`

### 3.2 Navigation 样本

Navigation 多了动作空间和历史轨迹：

```text
System:
You are an assistant trained to navigate the web screen.
Action space:
CLICK, INPUT, SCROLL, ...

Task:
Search weather for New York city.

History:
Action 1: CLICK ...

Observation:
<image>

Assistant:
{'action': 'INPUT', 'value': 'weather for New York city', 'position': [0.49, 0.42]}
```

源码对应：

- `data/dset_shared_navigation.py:81`：`NavigationDataset`
- `data/template/shared_navigation.py`：构造 action space 和 task prompt

### 3.3 SFT labels 为什么 prompt 是 -100

```mermaid
flowchart LR
    P["Prompt tokens<br/>用户指令 + 图片占位"] --> A["Answer tokens<br/>[0.72,0.18]"]
    LP["labels = -100<br/>不算 loss"] --> LA["labels = answer token id<br/>计算 loss"]
    P -.对应.-> LP
    A -.对应.-> LA
```

训练不是让模型复读 prompt，而是让模型在 prompt 条件下生成答案。

数学上，语言模型 loss 是：

```text
L = - sum_t log p(y_t | y_<t, prompt)
```

但这里只对答案 token 求和，prompt 部分被 `-100` mask 掉：

```text
L = - sum_{t in answer} log p(y_t | y_<t, prompt)
```

源码对应：

- `data/template/utils.py:40`：`batch_add_answer`

面试标准回答：

> SFT 训练中 prompt 是条件，不是监督目标，所以 labels 里 prompt 部分设为 -100，让 CrossEntropyLoss 忽略。模型只学习生成 assistant 的坐标或动作字典。

## 4. Qwen2-VL 到 ShowUI：输入是怎么进入模型的

### 4.1 图像 token 化

Qwen2-VL 的输入不是原始图片直接进 LLM，而是：

1. 图片 resize。
2. 切成 patch。
3. 视觉 encoder 编码 patch。
4. 在文本 token 序列中用多个 image token 占位。
5. 把 image token embedding 替换成视觉 embedding。

```mermaid
flowchart LR
    I["截图"] --> R["resize"]
    R --> P["切 patch<br/>14x14"]
    P --> M["spatial merge<br/>2x2"]
    M --> V["视觉 token"]
    T["文本 prompt<br/>含 <image_pad>"] --> E["展开成多个 image token"]
    V --> F["替换 image token embedding"]
    E --> F
    F --> LLM["LLM decoder"]
```

源码对应：

- `model/showui/image_processing_showui.py:296`：`_preprocess`
- `model/showui/processing_showui.py:86`：`ShowUIProcessor.__call__`
- `model/showui/modeling_showui.py`：视觉 embedding 替换逻辑

### 4.2 为什么 image token 要展开

Chat template 里通常只有一个 `<|image_pad|>`，但一张图会产生很多视觉 token。例如一张高分辨率截图可能产生 1296 个视觉 token。

所以 processor 要做：

```text
<image_pad> -> <image_pad><image_pad>...<image_pad>  共 N 个
```

源码对应：

- `model/showui/processing_showui.py:173`：`while self.image_token in text[i]`

面试标准回答：

> 文本 prompt 里只有一个图片占位符，但视觉 encoder 会输出多个视觉 token。为了让 LLM 序列长度和视觉 embedding 数量对齐，processor 会把单个 image token 展开成 N 个 image token，再用视觉 embedding 替换这些位置。

## 5. ShowUI 的核心创新：UI-Guided Visual Token Selection

### 5.1 直觉

GUI 截图和自然图片不同：

- 大量纯色背景。
- 相邻 patch 很多完全相似。
- 按钮、输入框、边框、文字区域具有清晰结构。
- 高分辨率截图会产生大量视觉 token。

因此，可以把相邻且相似的 patch 合成一个“UI component”，每个 component 内只抽一部分 token 参与部分层的计算。

### 5.2 UI graph 构造过程

```mermaid
flowchart LR
    A["截图"] --> B["切成 patch 网格"]
    B --> C["比较相邻 patch"]
    C --> D{"L2 差异 < 阈值?"}
    D -- 是 --> E["并查集合并"]
    D -- 否 --> F["保持不同 component"]
    E --> G["得到 UI connected components"]
    F --> G
    G --> H["patch_assign<br/>每个 patch 的 component id"]
```

源码对应：

- `model/showui/image_processing_showui.py:102`：`UnionFind`
- `model/showui/image_processing_showui.py:231`：`_build_uigraph`
- `model/showui/image_processing_showui.py:559`：`patch_assign_shared`

数学表达：

设 patch 向量为 `p_i` 和 `p_j`，如果它们相邻，并且：

```text
||p_i - p_j||_2 < tau
```

则连接这两个 patch：

```text
edge(i, j) = 1
```

连通分量就是 UI component。

通俗解释：

> 如果两个相邻小块颜色/纹理几乎一样，就认为它们属于同一个 UI 区域，比如同一块空白背景或同一个按钮内部。

### 5.3 patch_assign、patch_pos、select_mask 三件套

```mermaid
flowchart TB
    PA["patch_assign<br/>视觉 patch -> component id"] --> PP["patch_pos<br/>完整 input_ids 位置 -> component id"]
    PP --> SM["select_mask<br/>完整 token 位置 -> True/False"]
    SM --> DL["decoder layer<br/>只计算 True token"]
```

| 变量 | 粒度 | 含义 | 例子 |
|---|---|---|---|
| `patch_assign` | 视觉 patch 序列 | 每个视觉 patch 属于哪个 UI component | `[0,0,0,1,1,2]` |
| `patch_pos` | 完整 token 序列 | 文本 token 是 `-1`，视觉 token 是 component id | `[-1,-1,0,0,1,-1]` |
| `select_mask` | 完整 token 序列 | 当前层是否保留该 token 参与计算 | `[True,True,True,False,True,True]` |

源码对应：

- `model/showui/processing_showui.py:200`：初始化 `patch_pos`
- `model/showui/processing_showui.py:208`：把 `patch_assign` 写到视觉 token 位置
- `model/showui/processing_showui.py:214`：生成 `select_mask`
- `model/showui/utils.py`：`get_select_mask`

### 5.4 get_select_mask 的逻辑

目标：

- 文本 token 必须保留。
- 每个 UI component 至少保留一部分视觉 token。
- 单 patch component 不跳过，避免丢失小图标/小文字。

伪代码：

```python
retain_mask = (patch_pos == -1)  # 文本 token 全保留

for component_id in unique_components:
    positions = where(patch_pos == component_id)
    keep_num = max(1, int(len(positions) * (1 - skip_ratio)))
    keep_positions = uniform_sample_or_random_sample(positions, keep_num)
    retain_mask[keep_positions] = True
```

面试标准回答：

> `get_select_mask` 根据 UI component 对视觉 token 做抽样。文本 token 的 `patch_pos=-1`，必须全部保留；视觉 token 按 component 分组，每组保留一定比例，保证相似区域不会在每一层都重复计算。

### 5.5 decoder layer 怎么“跳过”token

```mermaid
flowchart LR
    H["hidden_states<br/>完整序列"] --> M["retain_mask"]
    M --> S["selected_hidden_states<br/>只取 True token"]
    S --> A["self-attention + MLP"]
    A --> W["写回原位置"]
    H --> C["clone 原 hidden_states"]
    C --> W
    W --> O["processed_hidden_states<br/>完整序列输出"]
```

源码对应：

- `model/showui/modeling_showui.py:808`：`Qwen2VLDecoderLayer`
- `model/showui/modeling_showui.py:972`：`ui_guide_forward`
- `model/showui/modeling_showui.py:1027`：取出 `selected_hidden_states`
- `model/showui/modeling_showui.py:1037`：clone 原始 hidden states
- `model/showui/modeling_showui.py:1053`：把选中 token 的输出写回

关键逻辑：

```python
selected_hidden_states = hidden_states[:, retain_mask, :]
block_outputs = attention_and_mlp(selected_hidden_states)
processed_hidden_states = hidden_states.clone()
processed_hidden_states[:, retain_mask] = block_outputs[0]
```

通俗解释：

> 被选中的 token 正常过 attention 和 MLP；没被选中的视觉 token 这一层不更新，直接沿用上一层的 hidden state。这样完整序列长度还在，但计算量下降。

## 6. 数学原理：面试够用版

### 6.1 Self-Attention 为什么贵

标准 attention：

```text
Q = XW_Q, K = XW_K, V = XW_V
Attention(Q,K,V) = softmax(QK^T / sqrt(d)) V
```

如果序列长度是 `N`，那么 `QK^T` 是 `N x N` 矩阵，复杂度约为：

```text
O(N^2 d)
```

GUI 截图 token 很多，所以 attention 很贵。

如果 token selection 后只保留 `M` 个 token，复杂度近似变为：

```text
O(M^2 d), M < N
```

这就是为什么减少视觉 token 能加速。

### 6.2 为什么不能随便丢 token

GUI grounding 依赖位置。如果随便丢 token，可能丢掉小按钮、小图标、文字边界。

ShowUI 的折中：

- 不按全局随机丢。
- 先按 UI component 分组。
- 每个 component 内保留代表 token。
- 文本 token 全保留。
- 单 patch component 保留，保护小元素。

### 6.3 Token Merging vs Token Selection

```mermaid
flowchart TB
    subgraph Merge["Token Merging"]
        M1["component 内多个 token"] --> M2["pool 成 1 个 token"]
        M2 --> M3["位置细节可能丢失"]
    end

    subgraph Select["Token Selection"]
        S1["component 内多个 token"] --> S2["选一部分 token 计算"]
        S2 --> S3["保留原始位置关系"]
    end
```

面试标准回答：

> Token merging 会把多个 token 聚合成一个，容易损失精确位置，这对 GUI grounding 不友好。ShowUI 选择 token selection，因为它只是在部分层少算一些 token，但保留了原 token 的位置索引和完整序列结构。

### 6.4 坐标归一化

模型输出 `[x, y]`，范围是 `[0, 1]`。

转像素坐标：

```text
pixel_x = x * image_width
pixel_y = y * image_height
```

为什么归一化：

- 不同截图分辨率不同。
- 归一化后模型输出格式统一。
- 方便跨 web、mobile、desktop。

源码对应：

- `api.py`：`extract_norm_point`
- `app.py`：`draw_point`
- `main/eval_screenspot.py`：`pointinbbox`

## 7. 训练流程

```mermaid
flowchart LR
    A["Dataset"] --> B["Prompt template"]
    B --> C["Processor<br/>input_ids/pixel_values/patch_pos/select_mask"]
    C --> D["batch_add_answer<br/>拼答案 + labels"]
    D --> E["DataLoader + collate_fn"]
    E --> F["ShowUI forward"]
    F --> G["CrossEntropy loss<br/>只算答案 token"]
    G --> H["DeepSpeed backward/step"]
    H --> I["LoRA 参数更新"]
```

源码对应：

- `train.py:206`：`main`
- `main/trainer.py`：训练循环
- `data/dataset.py`：`HybridDataset` 和 `collate_fn`

面试标准回答：

> 训练是标准多模态 SFT。数据集负责把截图、任务和答案转成 Qwen-style messages；processor 负责 tokenization 和图像 patch；`batch_add_answer` 拼接答案并构造 labels；模型用 causal LM loss 学习生成坐标或动作字典。工程上用 DeepSpeed、LoRA、bf16、gradient checkpointing 降低训练成本。

## 8. 评测流程

### 8.1 ScreenSpot Grounding

```mermaid
flowchart LR
    A["模型输出<br/>[x,y]"] --> B["解析为 list"]
    C["GT bbox<br/>[x1,y1,x2,y2]"] --> D["point in bbox?"]
    B --> D
    D -- True --> E["成功"]
    D -- False --> F["失败"]
```

源码对应：

- `main/eval_screenspot.py:43`：`pointinbbox`
- `main/eval_screenspot.py:84`：`validate_screenspot`

标准答案：

> ScreenSpot 的核心指标是预测点击点是否落在真实元素框内。它不要求点必须在中心，只要能点击到目标元素即可，这符合 GUI 操作实际需求。

### 8.2 Mind2Web / AITW Navigation

| 数据集 | 场景 | 评测关注 |
|---|---|---|
| Mind2Web | Web navigation | 操作类型、元素命中、step success、episode success |
| AITW | Mobile navigation | tap/swipe/type 等动作是否匹配 |

标准答案：

> Navigation 评测比 grounding 更复杂，因为要同时判断动作类型、动作参数和目标元素。一个动作类型对但坐标错，仍然可能失败；坐标对但输入文本错，也会失败。

## 9. 面试八股清单和标准答案

### 9.1 项目介绍类

**Q1：你这个项目是做什么的？**

标准答案：

> 这个项目是一个 GUI 视觉智能体项目，目标是让多模态大模型看懂屏幕截图，并根据用户任务输出可执行操作。它基于 Qwen2-VL-2B，支持两类能力：GUI grounding，也就是根据元素描述输出点击坐标；GUI navigation，也就是根据任务、截图和历史动作输出下一步动作。

**Q2：你主要参与了什么？**

标准答案：

> 我主要负责理解和整理 ShowUI 的整体训练与推理链路，包括数据如何构造成 Qwen-style 多模态 prompt，processor 如何把截图变成视觉 token，UI-guided token selection 如何减少冗余视觉 token，以及 grounding/navigation 的评测逻辑。我还对关键源码做了中文注释和文档化，方便课题组后续复现和扩展。

**Q3：这个项目难点在哪里？**

标准答案：

> 难点有三个。第一，GUI 截图分辨率高，视觉 token 很多，计算成本高。第二，GUI action 不是普通自然语言，不同设备动作空间还不一样，需要统一成结构化格式。第三，模型既要定位元素，又要在多步任务中理解历史状态，所以数据构造和评测都比普通 VQA 更复杂。

### 9.2 原理类

**Q4：ShowUI 为什么要做 UI-guided token selection？**

标准答案：

> 因为 GUI 截图里有大量重复区域，比如空白背景、纯色按钮、规则布局。普通 VLM 会把这些区域都变成视觉 token 并参与 attention，成本很高。ShowUI 先把相似相邻 patch 组成 UI component，再在每个 component 内选择部分 token 参与计算，从而减少冗余计算。

**Q5：UI graph 是怎么构造的？**

标准答案：

> 它把截图切成 patch，然后比较相邻 patch 的 L2 差异。如果两个 patch 差异小于阈值，就用并查集合并到同一个连通分量。最终每个连通分量就是一个 UI component，每个 patch 会得到一个 component id。

**Q6：为什么不用 OCR 或 HTML？**

标准答案：

> OCR 和 HTML 当然有帮助，但 ShowUI 的目标是视觉 GUI agent，也就是像人一样直接从截图理解界面。现实中不一定能拿到 HTML 或 accessibility tree，例如远程桌面、移动 App、图像化界面都可能只有截图。因此 ShowUI 主要依赖视觉输入。

**Q7：为什么 token selection 比 token merging 更适合 grounding？**

标准答案：

> Grounding 很依赖空间位置。Token merging 会把一个区域内多个 token 聚合成一个，可能损失细粒度位置；而 token selection 只是让部分 token 跳过部分层，原始 token 位置还在，能更好保留位置信息。

**Q8：Self-attention 为什么会成为瓶颈？**

标准答案：

> Self-attention 需要计算所有 token 两两之间的关系，复杂度大约是 `O(N^2)`。GUI 截图高分辨率，视觉 token 数量可能上千，所以 N 很大。减少参与 attention 的视觉 token，就能明显降低计算量。

### 9.3 代码类

**Q9：`patch_assign`、`patch_pos`、`select_mask` 分别是什么？**

标准答案：

> `patch_assign` 是视觉 patch 级别的 component id；`patch_pos` 是对齐到完整 input_ids 后的位置标记，文本 token 是 -1，视觉 token 是 component id；`select_mask` 是布尔 mask，表示哪些 token 在 UI-guided layer 中参与计算。

**Q10：ShowUI 在 decoder layer 里具体怎么跳过 token？**

标准答案：

> 它先根据 `select_mask` 取出需要计算的 token，形成 `selected_hidden_states`，只对这些 token 做 self-attention 和 MLP。然后 clone 原始 hidden states，把计算后的结果写回原位置，没选中的 token 直接沿用上一层表示。

**Q11：为什么 generation 时只有 prefill 阶段传 `patch_pos/select_mask`？**

标准答案：

> prefill 阶段处理完整 prompt，包括文本和视觉 token，所以需要 UI selection 信息。后续自回归阶段每次只新增文本 token，没有新的视觉 token，如果继续套用原来的视觉 mask 会不匹配，所以后续步骤不传。

**Q12：`batch_add_answer` 做了什么？**

标准答案：

> 它把答案字符串拼到 prompt 后面，并构造 labels。prompt 部分 labels 是 -100，不参与 loss；答案部分是真实 token id，参与 causal LM loss。

### 9.4 训练和工程类

**Q13：为什么用 LoRA？**

标准答案：

> ShowUI 基于 2B 多模态模型，直接全量微调成本高。LoRA 只在部分 Linear 层增加低秩适配参数，显存和训练成本更低，也方便保存和合并增量权重。

**Q14：为什么视觉 encoder 通常冻结？**

标准答案：

> 视觉 encoder 已经有较强通用视觉能力，冻结它可以减少显存和训练不稳定性。ShowUI 更关注让语言模型学会把 GUI 视觉特征映射到动作输出，所以默认主要调语言侧和适配层。

**Q15：为什么输出 action dict？**

标准答案：

> GUI 操作需要结构化参数，比如动作类型、输入文本、点击坐标。用 dict 可以统一不同设备和任务的动作格式，也方便后处理成真实点击、输入或滚动操作。

### 9.5 评测类

**Q16：Grounding 怎么判断对错？**

标准答案：

> 模型输出归一化点击点 `[x,y]`，如果这个点落在标注 bbox 内，就认为点击到了目标元素，样本成功。

**Q17：Navigation 和 Grounding 的评测区别？**

标准答案：

> Grounding 只判断一个元素位置是否正确；Navigation 要判断动作类型、动作参数、目标元素，甚至整条轨迹是否成功，所以更复杂。

**Q18：这个项目有什么不足？**

标准答案：

> 第一，它依赖截图视觉，对很小文字或遮挡元素仍可能不稳定。第二，动作输出是文本生成，可能出现格式错误。第三，训练和评测依赖特定数据集，真实桌面环境可能有 domain gap。第四，UI-guided token selection 的阈值和 skip ratio 需要根据场景调优。

## 10. 面试官模拟追问：由浅到深

### 第一轮：项目概览

面试官：你能用一分钟介绍 ShowUI 吗？

回答：

> ShowUI 是一个 GUI 视觉智能体模型，基于 Qwen2-VL-2B。它把截图、任务指令和历史动作作为输入，输出点击坐标或结构化动作。项目主要解决两个问题：一是 GUI grounding，定位界面元素；二是 GUI navigation，完成多步操作。它的核心创新是 UI-guided visual token selection，通过构建 UI patch 连通图减少冗余视觉 token 的计算。

面试官：它和普通多模态问答有什么区别？

回答：

> 普通多模态问答输出自然语言解释，而 ShowUI 输出可执行动作。它更关注坐标、动作类型、输入文本和历史状态，目标是控制 GUI，而不是聊天。

### 第二轮：源码实现

面试官：你能讲一下输入从图片到模型的过程吗？

回答：

> 图片先经过 image processor resize 和切 patch，得到视觉 token；文本指令经过 chat template 变成 Qwen 格式 prompt，其中 image placeholder 会被展开成多个 image token。之后模型用视觉 encoder 得到 image embeddings，并替换 input_ids 中 image token 对应的位置，最后送入 decoder 生成答案。

面试官：ShowUI 的 token selection 在哪一层实现？

回答：

> 前处理在 `image_processing_showui.py` 和 `processing_showui.py`，分别构造 UI graph 和 `select_mask`；真正跳过计算是在 `modeling_showui.py` 的 decoder layer 里，`ui_guide_forward` 只取 mask 为 True 的 token 做 attention/MLP，再写回完整 hidden states。

### 第三轮：数学原理

面试官：你说减少 token 能加速，能解释一下复杂度吗？

回答：

> Transformer self-attention 的主要计算是 `QK^T`，如果序列长度是 N，就是 N 乘 N 的注意力矩阵，复杂度约为 `O(N^2)`。GUI 截图视觉 token 多，所以 N 大。ShowUI 通过 selection 让部分层只计算 M 个 token，M 小于 N，复杂度近似降到 `O(M^2)`。

面试官：selection 会不会影响效果？

回答：

> 会有潜在影响，所以它不是全局随机丢 token，而是基于 UI component 分组，每个 component 保留代表 token，文本 token 全保留，小 component 也保留。这样尽量减少冗余区域计算，同时保护关键小元素。

### 第四轮：项目反思

面试官：如果让你改进 ShowUI，你会怎么做？

回答：

> 我会从三方面改进。第一，动作输出加结构化约束或 function calling，减少格式错误。第二，把 UI graph 的阈值或 token selection 策略做成自适应，而不是固定 skip ratio。第三，把模型输出接到真实执行环境，比如 Playwright 或桌面自动化，构建 observe-act-observe 闭环，并收集失败样本做迭代训练。

## 11. 你必须掌握的知识点清单

### 多模态基础

- VLM 是什么。
- Qwen2-VL 的图文输入格式。
- image patch / visual token / image embedding。
- chat template 的作用。
- causal LM loss。
- SFT 和 instruction tuning。

### Transformer 基础

- token embedding。
- self-attention 公式。
- attention 复杂度 `O(N^2)`。
- position embedding / RoPE 的作用。
- decoder-only generation。
- prefill 和 decode 的区别。

### GUI Agent 基础

- grounding。
- navigation。
- action space。
- coordinate normalization。
- observe-act loop。
- history trajectory。
- function-call style action。

### ShowUI 专属

- UI connected graph。
- Union-Find 并查集。
- patch L2 distance。
- token selection vs token merging。
- `patch_assign`。
- `patch_pos`。
- `select_mask`。
- ScreenSpot point-in-bbox。
- AITW / Mind2Web navigation metrics。

### 工程训练

- LoRA。
- QLoRA。
- DeepSpeed。
- bf16 / fp16。
- gradient checkpointing。
- mixed dataset sampling。
- labels `-100` mask。

## 12. 简历表述：任务背景 -> 方法/实现 -> 实验结果/产出

### 版本 A：稳妥真实参与版

任务背景：

> 面向 GUI Agent 场景，课题组需要构建一个能够理解屏幕截图并输出可执行操作的多模态模型，用于支持 UI 元素定位和多步界面导航任务。

方法/实现：

> 基于 ShowUI / Qwen2-VL-2B 源码梳理并参与整理完整技术链路，包括 GUI grounding 与 navigation 数据构造、Qwen-style 多模态 prompt、视觉 patch token 化、UI-guided token selection、LoRA/DeepSpeed 微调流程和 ScreenSpot/AITW/Mind2Web 评测逻辑；重点分析 `patch_assign`、`patch_pos`、`select_mask` 在 processor 与 decoder layer 中的传递和计算逻辑。

实验结果/产出：

> 形成项目复现和面试交接文档，补充关键源码中文注释，沉淀 GUI Agent 项目流程图、源码阅读路线、核心原理说明和面试问答材料，为后续数据构建、模型微调和真实 GUI 执行闭环接入提供基础。

### 版本 B：更偏算法能力

任务背景：

> 高分辨率 GUI 截图会产生大量视觉 token，直接使用 VLM 进行 GUI grounding 和 navigation 存在计算成本高、动作格式不统一、历史状态难建模等问题。

方法/实现：

> 研究并整理 ShowUI 的 UI-guided visual token selection 机制：基于截图 patch 的 L2 差异构建 UI connected graph，通过并查集生成 UI component，并在 Transformer decoder 部分层中按 component 选择代表 token 参与 attention/MLP 计算；同时将不同设备的 GUI 操作统一建模为结构化 action dict。

实验结果/产出：

> 完成 ShowUI 核心代码链路拆解与中文注释，系统总结从截图输入、视觉 token 展开、UI graph 构造、token selection 到动作生成的完整流程；输出面向面试的数学原理、代码逻辑和评测指标文档。

### 版本 C：更偏工程落地

任务背景：

> 为支持 GUI 自动化和 Computer Use，需要让多模态模型从屏幕截图中识别可交互元素，并生成点击、输入、滚动等可执行操作。

方法/实现：

> 基于官方 ShowUI 项目完成工程链路梳理，分析 API/Gradio 推理入口、训练入口、数据集封装、prompt 模板、SFT labels 构造、LoRA 微调配置和评测脚本；整理 grounding 与 navigation 两类任务的数据格式和输出协议，并补充关键源码注释。

实验结果/产出：

> 产出可交接的项目掌握手册和源码注释，明确最小推理闭环、本地模型推理、训练微调和评测路径；为后续接入 Playwright/桌面自动化执行器、构建 observe-act-observe GUI Agent demo 奠定基础。

## 13. 你可以对面试官说的“我做了什么”

不要说：

> 我只是看了源码。

要说：

> 我负责把 ShowUI 的论文思路和代码实现对齐起来，梳理了从 GUI 数据、prompt 构造、processor、UI graph、token selection、训练 loss 到评测指标的完整链路，并对关键代码做了注释和文档沉淀。这个过程让我能解释模型为什么这么设计，以及每个关键变量在代码里怎么流动。

更强一点：

> 在理解源码的基础上，我还总结了后续可扩展方向，比如把动作输出接入真实 GUI 执行器、用结构化解码降低格式错误、对 token selection 的 skip ratio 做 ablation，以及构造小规模自定义 GUI grounding 数据。

## 14. 后续学习路线

第一天：

- 读本文档第 1-6 节。
- 能画出整体流程图。
- 能解释 grounding 和 navigation。

第二天：

- 读 `data/` 和 `model/showui/processing_showui.py`。
- 能讲清 `patch_assign`、`patch_pos`、`select_mask`。

第三天：

- 读 `model/showui/modeling_showui.py`。
- 能讲清 decoder layer 怎么跳过 token。

第四天：

- 背第 9-10 节面试题。
- 用自己的话回答一遍。

第五天：

- 准备简历表述。
- 做一次模拟面试，把回答录音或写下来，再逐条修改。
