# 完整工作流检查记录

> 本文保留当时的检查结果。当前支持范围和操作方式请看[使用指南](../README.md)。

## 2026-09-22：统一公开入口和完整 CPU 预检

默认使用流程为 `init → run → report`。`run` 已负责预检、冻结任务和调用执行器；
`plan` 与 `validate` 是可选检查，不要求用户重复执行。`plan` 默认说明任务、共享初始
pose、刚体移动策略及连接长度；`--details` 和 `--format json` 保留完整解析信息。
`init` 只在选择器明确时推断任务类型，混合、缺失或矛盾的选择器会报错。
默认帮助和 YAML 减少重复默认值，原有高级命令及显式参数仍可使用。

普通生成的 α／β 结构由 RFD3 决定。下方 2026-09-21 的完整骨架构建、参考地标和
螺旋支撑流程属于**显式选择参考骨架的模式**，不是普通任务的必需步骤。
本次不增加二级结构限制、pose 评分或新科学阈值。

原先 `prevalidate_rfd3_input` 主要核对 atom array 和局部对称特征；schema 3 进一步
执行原生 sampler 兼容性检查及完整 Atom14 推理特征流水线。语义审计和特征审计复用
同一份已构建结构，避免对范围 contig 二次抽样；预检保存并恢复调用方随机状态。
报告分别记录输入构建、sampler、运行特征是否通过，失败不能报告为全特征通过。

没有提供已解析训练配置时，报告明确使用 `shipped_source_configuration`；提供配置时
记录 `provided_training_configuration`，并保存解析后变换及 SHA256。这不加载权重，
不验证 checkpoint 兼容性或神经网络 forward，也不证明 GPU 内存足够或生成质量达标。
判定逻辑见 [公式与判定文档第 26 节](../DECISION_RULES.zh-CN.md#26-统一入口与预检的判定边界)。

本次 11 个定向测试文件合计 **208 tests、35 subtests 通过**，覆盖入口语义等价、
旧命令兼容、简短/详细计划、普通及 mobile scaffold 的完整特征处理、错误 sampler 和
错误特征配置的拒绝、worker 真实参数传递。`git diff --check`、新增模块 Ruff 和相关
代码关键错误检查通过；本次未新增 GPU 作业，不沿用 CPU 结果声称生成质量已经验证。

## 2026-09-21：显式完整骨架模式

本轮修复覆盖公开任务输入、完整骨架构建、原生 RFD3 生成区交接、采样控制、输出审计和批次状态。
结论是这些环节已有可执行的检查与拒绝路径；不代表学习模型的稳定生成率已经验证。

```mermaid
flowchart LR
  A[design + contig + blueprint] --> B[编译身份与精确长度]
  B --> C[全装配 seed / torsion 联合构建]
  C --> D{独立骨架验收}
  D -->|失败| U[unresolved 报告]
  D -->|通过| E[冻结 task / CIF / artifact]
  E --> F[RFD3 原生输入与特征核对]
  F --> G[partial diffusion 与干净预测引导]
  G --> H[输出 CIF 独立验收]
  H --> I[逐 design 结果与整批完整性汇总]
```

| 环节 | 本轮修复或核对 | 失败如何处理 |
|---|---|---|
| 长度、连接与固定身份 | 以实际编译 contig 为准，模板和目标不同长度用显式 H/L 地标映射 | 缺映射或重新编译改变长度即拒绝 |
| pose 与生成区 | 整个 joint seed 的刚体变量和全部生成区扭转角共同优化，包含完整对称装配碰撞 | 有限 CPU 预算找不到合格见证则 unresolved |
| 螺旋支撑 | 每条声明支撑边独立达标；真实生成 alpha 螺旋不得漏声明、不得把同一长螺旋拆开冒充伙伴 | 参考和最终输出分别拒绝 |
| 生成骨架 | 实际 N/CA/C/O 键长、键角、肽平面及非局部骨架碰撞为必需验收 | CA 合格不能掩盖其余骨架损坏 |
| 空间穿插 | 有限 CA 线段距离和参考变形净空证书 | 不能提供证书或实际距离不足则不合格；不作全噪声轨迹/自结证明 |
| 输入交接 | 原生 partial 输入、实际原子身份、固定坐标/序列掩码及群帧逐项核对 | 缺失/重复/错误掩码/错误群对应即拒绝 |
| 刚体移动 | seed、参考、生成区候选和 controller/patch 状态共同准备、共同提交 | 任一检查失败则整步回退 |
| 移动投影 | 提案投影使用新提案条件，修复读取旧固定坐标而把 seed 拉回的问题 | 正式条件只在通过后更新 |
| sampler 出口 | 独立重测最终 N/CA/C/O，保存明确的 contract_met | 原始失败结构可保存作诊断，不算合格 |
| 输出审计 | 从 CIF 重测；移动模式重放历史并核对所有固定原子 | 缺移动记录、固定原子不符、任何必需审计失败都不通过 |
| 写盘 | 准备目录完整写好后 rename；逐 design 结构先发布、元数据最后发布 | 不暴露半写的可运行准备目录，不覆盖已有任务 |
| 批次异常 | 每个 design 隔离；普通异常继续，连续三次或致命异常停止 | 保存 generated / failed / not_run，保留已有输出的审计 |
| 汇总与后处理 | 验证冻结预期身份、数量、当前元数据和结构是否存在；不沿用缺失报告的旧通过状态 | 部分结果保持 partial；重审不能补出尚未生成的设计 |

公式、系数、来源及触发条件集中在 [DECISION_RULES 第 25 节](../DECISION_RULES.zh-CN.md#25-完整骨架的联合构建partial-diffusion-与-v2-验收)，
入口见 [完整骨架使用说明](../COMPLETE_SCAFFOLD.zh-CN.md)。

## 验证证据

- 全套 `tests/rfd3_mosaic/unit`：1201 passed，197 subtests passed；CPU，Python 3.14，未加载学习模型权重。
- 随后补充当前结果文件完整性及旧氢键统计修复，相关定向回归：61 passed。
- 联合构建 Jacobian 经数值差分核对，覆盖 C2/D2；优化器成功但装配验收失败的例子必须拒绝。
- 最后对公开构建、真实 controller 状态隔离和移动 sampler 的定向检查：17 passed。
- 原生 sampler 用确定性替代 denoiser 测试接受、回退、后续 conditioning 与最终独立验收；这验证控制流程，不能替代真实模型结果。
- 公开移动任务经过 prepare、重新编译、原生 input builder 与最终 feature aggregator 的身份/掩码检查。
- 实际 C3/PI25 参考的联合 CPU 构建得到通过见证：每链 61 个 seed 残基加 90 个生成残基，总长 151。闭合最大误差约 0.000290 Å；参考地标最大偏差约 1.409 Å，低于该任务声明的 2 Å；全装配骨架碰撞检查通过。原生预检报告三条链各 151 个残基。
- `git diff --check` 通过；新增核心模块 Ruff 通过；全项目关键错误检查排除了既有 jaxtyping 字符串注解误报后通过。全项目所有样式规则尚非零告警，不能称全部 lint 已清空。

本地原始证据保存于工作区 `rfd3-mosaic-review/scaffold-workflow-2026-09-20/`，包含
`prepared-c3-v2-joint/preparation_report.json`、`native-v2-review-20260921/rfd3_prevalidation.json`、
`mosaic-final-unit-20260921.log` 和 `mosaic-final-targeted-20260921.log`。
测试环境与本地参考文件不作为发行包依赖，也不在文档中冒称远程 GPU 验证。

## 仍有明确边界

完整骨架模式需要显式参考；普通 de novo 模式不能因新增入口就获得参考限定的螺旋排布保证。
有限优化不保证任意长度均有解，不能保证每个 Cn/Dn 组合均有高成功率。已实现的 alpha 支撑
不等于真正 coiled-coil、侧链疏水核心、序列可设计性或实验稳定性。
本轮没有新增 GPU 作业；发布前仍需用固定版本、固定任务和不变验收标准证明真实模型生成质量。
这一步是验证，不应通过反复放宽门槛来改变成功定义。

### 2026-09-21 GPU 启动故障定位

`d95bf6c` 在两个执行环境中的 locked 和 mobile 首例
均在 `apply_scaffold_input` 的 compiler contract SHA256
校验退出，尚未执行扩散。CPU 跨平台逐字段比对发现仅 C3 旋转矩阵四个
浮点元素有约 `5.6e-17` 差异。`faa2912` 和 `e38ac32` 在哈希和矩阵身份检查中统一 12 位小数
表示，保留文件哈希及其余约束；增加可移植性和真实变更拒绝测试。
调度成功、首例执行成功与科学指标达标必须分别报告。

后续实际 GPU 首例已越过编译校验，但在 `PadTokensWithVirtualAtoms`
因生成区仅含 N/CA/C/O、缺少 CB 退出。完整 CPU 特征链路进一步发现：
虚拟原子继承旧 orbit slot 造成重复，以及 dense 侧链改名后 transport 误用
模型槽名称查找真实固定原子。`1ae0898` 修复包含：

- 仅对推理时可填充、序列未固定且严格 N/CA/C/O 顺序的主链 token，使用 CA
  初始化虚拟侧链槽；不是重建物理 CB，已有原子坐标保持不变。
- 新 orbit key 为 `(原已验证 slot, padding ordinal)`；真实原子 ordinal=0，
  虚拟原子从 1 编号。每个对称副本必须拥有相同且无重复的 key 集合，
  再映射成连续 slot。不能仅按数组位置猜测对应关系。
- 固定原子运输绑定使用 `gt_atom_name` 保存的化学名称，保留身份唯一性、
  全部固定原子覆盖和坐标检查；不使用 dense 模型内部 V0/V1 名称。

新增完整 `ContigJsonDataset → build_atom14_base_pipeline` CPU 回归测试。
实际 LHD101 locked/mobile 输入均需通过该完整流程后再提交 GPU；原有
当时 `prevalidate_rfd3_input` 的 atom-array 预检本身不能替代全特征流程验证；
2026-09-22 的 schema 3 已将完整特征流程接入这个入口，见上文。

`1ae0898` 的 mobile 首例进一步发现推理入口仍保留 locked-only 的旧 guard，导致已绑定
transport 的 mobile scaffold 在采样前被拒绝。`7d46735` 入口修复允许带 v2 backbone contract、
匹配 base-contract fingerprint、正确 transport 方法/版本、固定原子与完整逐残基
运输表的 mobile 输入；缺失/错配 transport 仍拒绝。全特征回归同时调用实际
`ensure_inference_sampler_matches_design_spec`，覆盖入口、构建和特征处理三层。
