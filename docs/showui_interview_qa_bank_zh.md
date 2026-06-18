# ShowUI 面试题库与浅显标准答案

> 用法：先背“短答案”，再理解“展开答案”。真实面试不要机械背诵，要用自己的话讲。

## 1. 项目总览

### Q1：ShowUI 是什么？

短答案：

> ShowUI 是一个面向 GUI Agent 的多模态模型，输入屏幕截图和任务指令，输出点击坐标或结构化动作。

展开答案：

> 它基于 Qwen2-VL-2B，把 GUI 任务建模为 Vision-Language-Action 问题。模型既能做 GUI grounding，也就是根据元素描述定位坐标；也能做 navigation，也就是根据任务和历史动作预测下一步操作。

### Q2：这个项目解决了什么问题？

短答案：

> 让多模态模型像人一样看屏幕，并生成可执行 GUI 操作。

展开答案：

> 传统 GUI agent 常依赖 HTML、accessibility tree 或 API 元信息，但真实场景中不一定能拿到这些结构化信息。ShowUI 直接从截图理解界面，输出点击、输入、滚动等动作，更接近人类使用电脑和手机的方式。

### Q3：ShowUI 的核心贡献是什么？

短答案：

> 三点：UI-guided token selection、VLA streaming、GUI instruction tuning 数据。

展开答案：

> 第一，它针对 GUI 截图冗余多的问题，用 UI connected graph 做视觉 token selection。第二，它把视觉、语言和动作统一成 interleaved VLA streaming。第三，它整理了 grounding 和 navigation 数据，让模型学会输出坐标和动作。

## 2. GUI Agent 基础

### Q4：什么是 GUI grounding？

短答案：

> 给截图和元素描述，输出元素位置。

展开答案：

> 比如输入一张网页截图和 “Search button”，模型输出 `[0.72, 0.18]`。这个坐标是归一化坐标，表示按钮在截图中的相对位置。

### Q5：什么是 GUI navigation？

短答案：

> 给任务、截图和历史动作，输出下一步操作。

展开答案：

> 比如任务是“搜索纽约天气”，当前截图是浏览器首页，模型可能输出 `{'action':'CLICK','position':[0.49,0.42]}`，下一步再输出输入文本或回车等动作。

### Q6：Grounding 和 Navigation 的区别？

短答案：

> Grounding 是找位置，Navigation 是做决策。

展开答案：

> Grounding 通常是单步定位一个元素；Navigation 是多步任务，需要理解任务目标、当前界面、历史动作和下一步行动，所以更复杂。

### Q7：为什么动作要用字典格式？

短答案：

> 因为 GUI 操作需要结构化参数。

展开答案：

> 点击需要坐标，输入需要文本，滚动需要方向。统一成 `{'action':..., 'value':..., 'position':...}` 后，不同设备和任务都能用同一种格式表示，也方便后处理成真实操作。

## 3. 多模态输入和 Qwen2-VL

### Q8：Qwen2-VL 怎么处理图片？

短答案：

> 图片先切成 patch，经过视觉 encoder 得到视觉 token，再和文本 token 一起送入 LLM。

展开答案：

> 文本 prompt 中有 image placeholder，但一张图会对应很多视觉 token，所以 processor 会把 image placeholder 展开成多个 image token，再用视觉 encoder 的 embedding 替换这些位置。

### Q9：什么是 visual token？

短答案：

> visual token 是图片 patch 的向量表示。

展开答案：

> 类似文本会被切成 token，图片也会被切成小块 patch，每个 patch 经过视觉 encoder 后变成一个向量，这个向量就是视觉 token。

### Q10：为什么 GUI 截图会有很多 visual token？

短答案：

> 因为 GUI 截图分辨率高，而且需要保留细节。

展开答案：

> UI 元素可能很小，比如按钮、图标、文字。如果把图片缩太小会丢细节，所以通常保留较高分辨率，这会产生大量 patch 和 visual token。

## 4. UI-Guided Token Selection

### Q11：为什么需要 UI-guided token selection？

短答案：

> 为了减少 GUI 截图里的冗余视觉 token 计算。

展开答案：

> GUI 截图里有很多纯色背景和重复布局，这些区域产生的 token 信息重复。如果每层 Transformer 都计算它们，成本很高。ShowUI 用 UI graph 找到相似区域，每个区域只保留部分 token 参与计算。

### Q12：UI graph 是什么？

短答案：

> UI graph 是把相邻相似 patch 连起来形成的连通图。

展开答案：

> 每个 patch 是图里的节点。如果两个相邻 patch 的 L2 差异小于阈值，就连一条边。最后每个连通分量代表一个 UI component。

### Q13：为什么用并查集？

短答案：

> 并查集适合快速合并连通区域。

展开答案：

> 构建 UI graph 时，需要不断把相邻且相似的 patch 合并成同一组。并查集可以高效完成 union 和 find 操作，最后得到每个 patch 所属的 component。

### Q14：patch_assign 是什么？

短答案：

> 它记录每个视觉 patch 属于哪个 UI component。

展开答案：

> 例如 `[0,0,0,1,1,2]` 表示前三个 patch 属于 component 0，接下来两个属于 component 1，最后一个属于 component 2。

### Q15：patch_pos 是什么？

短答案：

> 它把 component id 对齐到完整 token 序列。

展开答案：

> `patch_assign` 只对应视觉 patch，而模型输入还有文本 token。`patch_pos` 和 `input_ids` 一样长，文本位置是 `-1`，视觉位置填 component id。

### Q16：select_mask 是什么？

短答案：

> 它表示哪些 token 在某些 decoder layer 中参与计算。

展开答案：

> `True` 的 token 会进入 attention/MLP，`False` 的视觉 token 会跳过当前层。文本 token 一般全部是 `True`。

### Q17：ShowUI 是怎么跳过 token 的？

短答案：

> 只取 mask 为 True 的 token 做 attention，再写回原序列位置。

展开答案：

> 在 decoder layer 中，代码用 `retain_mask` 取出 `selected_hidden_states`，只对这些 token 做 self-attention 和 MLP。处理完后 clone 原始 hidden states，把结果写回被选中的位置，没选中的 token 直接沿用上一层表示。

### Q18：Token selection 和 token merging 有什么区别？

短答案：

> selection 是少算一部分 token，merging 是把多个 token 合成一个。

展开答案：

> Token merging 可能损失精细位置信息，而 GUI grounding 很依赖坐标。ShowUI 用 selection 保留原始 token 位置，只是在部分层减少计算，更适合 UI 定位。

## 5. 数学原理

### Q19：Self-attention 的公式是什么？

短答案：

> `softmax(QK^T / sqrt(d))V`。

展开答案：

> 输入 hidden states 经过线性变换得到 Q、K、V。Q 和 K 做点积得到 token 间相关性，再 softmax 成权重，最后加权求和 V。

### Q20：为什么 attention 复杂度是 O(N^2)？

短答案：

> 因为每个 token 都要和所有 token 计算关系。

展开答案：

> 如果序列长度是 N，QK^T 会得到一个 N 乘 N 的矩阵，所以主要计算量随 N 的平方增长。

### Q21：减少 token 为什么能加速？

短答案：

> 因为 attention 复杂度和 token 数平方相关。

展开答案：

> 如果从 N 个 token 减到 M 个 token，attention 近似从 `O(N^2)` 变成 `O(M^2)`。M 比 N 小很多时，加速明显。

### Q22：L2 patch 差异怎么理解？

短答案：

> 衡量两个 patch 像不像。

展开答案：

> 把两个 patch 看成向量，计算它们差值的二范数。如果差异小于阈值，就认为它们视觉上很相似，可以属于同一个 UI component。

### Q23：为什么坐标要归一化到 0-1？

短答案：

> 为了适配不同分辨率。

展开答案：

> 不同截图宽高不同，如果直接输出像素坐标，模型要适配很多尺度。归一化后 `[0.5,0.5]` 永远表示图像中心，更稳定。

## 6. 训练

### Q24：ShowUI 是怎么训练的？

短答案：

> 用多模态 SFT，让模型根据截图和指令生成坐标或动作。

展开答案：

> 数据集把样本转成 Qwen-style messages，processor 生成 token 和视觉 patch，答案拼到 assistant 侧，labels 中 prompt 部分为 -100，只对答案 token 计算 causal LM loss。

### Q25：为什么 labels 里 prompt 部分是 -100？

短答案：

> 因为 prompt 是条件，不是要模型学习生成的答案。

展开答案：

> 训练目标是让模型在给定 prompt 后生成答案。如果 prompt 也算 loss，就等于让模型学习复读输入，没意义。所以把 prompt labels 设为 -100，让 loss 忽略。

### Q26：LoRA 是什么？

短答案：

> LoRA 是低秩参数高效微调方法。

展开答案：

> 它不直接更新大模型全部参数，而是在部分线性层旁边加低秩矩阵，只训练这些小矩阵。这样显存和存储成本更低。

### Q27：为什么用 DeepSpeed？

短答案：

> 为了节省显存并支持大模型分布式训练。

展开答案：

> DeepSpeed 可以做 ZeRO 优化、梯度累积、混合精度等，适合训练多模态大模型。

### Q28：为什么用 bf16？

短答案：

> bf16 能节省显存，同时数值范围比 fp16 更稳。

展开答案：

> 大模型训练常用混合精度。bf16 占用 16 bit，但指数范围接近 fp32，训练稳定性通常比 fp16 好。

## 7. 评测

### Q29：ScreenSpot 怎么评估？

短答案：

> 看预测点是否落在真实 bbox 内。

展开答案：

> 模型输出 `[x,y]`，评测代码把真实 bbox 转成 `[x1,y1,x2,y2]`，如果 `x1 <= x <= x2` 且 `y1 <= y <= y2`，就算成功。

### Q30：Mind2Web 怎么评估？

短答案：

> 看操作类型、目标元素和步骤是否成功。

展开答案：

> 它不仅判断模型是否点击到了正确元素，还判断动作类型和文本参数是否正确，并统计 step success 和 episode success。

### Q31：AITW 怎么评估？

短答案：

> 看移动端动作是否和参考动作匹配。

展开答案：

> AITW 包含 tap、swipe、type 等移动端操作。评测会比较动作类型、触点、滑动方向和输入文本。

## 8. 工程与风险

### Q32：ShowUI 输出动作时可能有什么问题？

短答案：

> 可能格式错、坐标错、动作类型错。

展开答案：

> 因为动作是通过语言模型生成的字符串，如果生成格式不符合字典或 list，就解析失败。即使格式正确，也可能点击错元素或输入错文本。

### Q33：如何减少格式错误？

短答案：

> 用结构化解码、function calling 或输出校验重试。

展开答案：

> 可以限制输出 schema，比如 JSON schema；也可以解析失败后让模型重新生成；或者把动作类型做成分类头，坐标做成回归头。

### Q34：ShowUI 有哪些局限？

短答案：

> 小元素难、格式可能错、真实环境 domain gap、selection 策略需调参。

展开答案：

> GUI 真实环境变化很大，截图质量、分辨率、语言、主题都会影响模型。UI-guided selection 虽能加速，但阈值和 skip ratio 也可能影响准确率。

### Q35：如果让你继续做，你会怎么改？

短答案：

> 接真实执行器、结构化输出、自适应 token selection、做 ablation。

展开答案：

> 我会把输出接入 Playwright 或桌面自动化，形成 observe-act-observe 闭环；用结构化约束降低格式错误；让 token selection 策略根据 UI component 大小和重要性自适应；最后做 skip ratio 和阈值的消融实验。

## 9. 简历追问准备

### Q36：你为什么说这是 VLA 模型？

短答案：

> 因为它同时处理视觉、语言和动作。

展开答案：

> 视觉是 screenshot，语言是 task/query/action space，动作是点击、输入、滚动等结构化输出。模型把这三者统一到一个生成式框架里。

### Q37：你实际产出了什么？

短答案：

> 我完成了源码链路拆解、关键代码注释、原理文档和面试材料。

展开答案：

> 具体包括数据构造、processor、UI graph、token selection、训练 loss、评测指标的完整文档化，并把源码关键位置加了中文注释，方便课题组后续复现、扩展和交接。

### Q38：你最熟悉哪段代码？

短答案：

> 我最熟悉 processor 和 decoder token selection 链路。

展开答案：

> 从 `image_processing_showui.py` 构建 `patch_assign`，到 `processing_showui.py` 生成 `patch_pos/select_mask`，再到 `modeling_showui.py` 的 `ui_guide_forward` 只计算选中 token，这条链路是 ShowUI 的核心。

### Q39：你能现场画一下 ShowUI 流程吗？

短答案：

> 可以，按“截图和任务 -> processor -> UI graph -> select mask -> decoder -> action”画。

展开答案：

> 先画输入截图和任务，再画 processor 切 patch 和文本 token 化，然后画 UI graph 生成 component，再画 select mask 控制 decoder 层计算，最后画生成坐标或动作字典。

### Q40：一句话总结你的项目价值？

短答案：

> 我把 GUI 视觉智能体从论文思想到源码实现和面试表达完整打通了。

展开答案：

> 这个项目让我理解了多模态模型如何从截图理解界面并输出动作，也掌握了高分辨率视觉 token 优化、结构化动作建模、多模态 SFT 和 GUI Agent 评测。
