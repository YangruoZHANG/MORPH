# 与 main 最终结果一致的跨树候选接触模块

本包是此前口头称为“CMI-E 部分”中，**实际生成 main 最终跨树接触结果的那部分代码**。正式交付名称明确为 cross-tree candidate contacts。它计算候选接触与排序，不执行条件互信息显著性检验；不把另一个历史 CMI-E 算法的结果冒充 main 结果。

**最终轨迹、原始计数、状态成员和区域 cohort 全部固定。本包原样抽取 main 实际调用的 `contacts` 函数，函数体未改，来源行号和哈希见 provenance/SOURCE_MANIFEST.json。没有重选树，也没有新增模型或阈值。**

## 一键复现

建议 Python 3.13.9。在解压后的本目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_main.py
```

Linux/macOS 将 `.venv\Scripts\python.exe` 替换为 `.venv/bin/python`。

提供完整的乳腺示例输入，不依赖原工程目录。输出位于 `results/`。需要再次运行时指定新的空目录：

```powershell
python run_main.py --output results_second_run
```

程序重新计算全部候选，而不是复制参考 CSV；随后自动逐列比较两份参考表，检查固定轨迹参考文件未变，写出 `VERIFICATION.json`。

## 对应的 main 结果

| 事件 | 来源 | 接收 | 配体/受体 | 图中距离 | 状态 |
|---|---|---|---|---|---|
| E1 | R0 Stromal | R1 B_cell | CXCL12 / CXCR4 | 7.111808 µm | 描述性候选接触 |
| E2 | R2 Malignant_epithelial | R1 CD8_T | CD274 / PDCD1 | 48.943298 µm | 描述性候选接触 |

在各已固定 cohort 的实际成员内，筛选配体/受体计数均大于零、原始空间距离不超过 60 µm 的细胞对。排序分数为：

```text
q_LR = sqrt(log1p(L / source_depth * median_depth)
            * log1p(R / receiver_depth * median_depth))
       * exp(-0.5 * (distance_um / 30)^2)
```

其中 median_depth 是全体观测细胞的测量面板总计数中位数。`q_LR` 在这里是排序评分的记号，**不是 FDR q-value**。每个预定义事件取最高分者用于展示；完整候选仍全部输出。`formal_call=False` 保持原结果的证据级别。

## 代码与文件

- `main_contact_kernel.py`：原始计算函数的逐字提取，完整核心代码。
- `run_main.py`：独立输入加载、执行、输出和对照核验入口。
- `inputs/`：原始计数、按原始细胞 ID 对齐的坐标/身份、完整细胞—状态成员、四个相关固定区域 cohort。
- `reference/`：原 main 全部候选、两条展示接触，以及固定主轨迹/辅助定位边。
- `evidence/`：已经完成的同版本验证源表，见下一节。
- `provenance/`：来源与原函数哈希、交付前实际执行结果。

本模块只复现 main 的跨树候选接触部分，不包含建树、论文或整套可视化流程。自己的模拟数据需要另行对齐基因、坐标、身份和 cohort 定义；本示例不能用两条展示接触去反造模拟真值。

## 后续检验与结果固定的关系

后续检验为固定结果补证据，不会自动重选或替换轨迹。本包附带的已有材料按证明范围分开：

| 附件 | 可以说明什么 | 不据此声称什么 |
|---|---|---|
| READINESS / FRESH_RAW_INPUT_REPRODUCTION | 原始计数可重建相同的 36 组森林及父边 | 不能据此证明配体—受体作用为因果 |
| COMPLETE_FAMILY_STATE_ASSOCIATIONS | 原同版本 gene-disjoint 程序—状态关联验证 | 不能直接作为 E1/E2 功能效应显著性的检验 |
| EVERY_FOREST_THREE_TECHNICAL_REPEATS | 同版本检测率扰动的敏感性/稳健性 | 不代表每条父边都稳定，也不代表独立患者重复 |
| ALL_MATCHED_UNIT_SCORES | 60 组同输入开发对照中各指标的实际表现 | 不作为 1,000 组独立测试，更不改写 main 中的原模拟成绩 |
| MAIN_SOURCE_REPRODUCTION | main 图源、主路径和接触计算与固定来源一致 | 不赋予候选接触额外的统计显著性 |

这些表是原已完成的验证材料。本独立模块本次重新执行的是候选接触重算与参考一致性核验，没有重新运行建树、gene-disjoint refits 或技术重复。**旧 v7.8.0 的 breast EMT / melanoma ECM_Remodeling 两条 supported 关系来自不同算法与输入，不是对 main E1/E2 的同一项后续检验，因此不作为本包的直接证据。**

若新的检验发现实现错误，应明确记录并另立修正版；不能为了通过检验而静默改变这份固定结果。
