# Mosaic V2.0 / V2.1 实验入口

本地与其他 GitHub 分支存在双向分叉，具体缺失项、验证范围及服务器取码方法见
[2026-12-07 版本对照](VERSION_MAP_20261207.zh-CN.md)。

本分支以工作区 `rfd3-mosaic/` 的实际内容（含未提交源码）建立独立快照，
不是以公开的 d8d803f 为开发基线。快照提交为 `9a81d1b`。
其他实验目录中未提交的 backbone_delivery 原型不在这次基线中。

## 精简对照

使用 `examples/rfd3_mosaic/minimal_c3.yaml`，通过现有 render/run 入口执行。
首版只接受固定界面、C3、explicit_all_copy、全噪声生成任务。
移动界面、柱坐标约束、完整 scaffold contract、partial diffusion、
需要新建额外界面的任务会明确拒绝，不能静默舍弃这些任务的要求。

```yaml
sampling:
  preset: exact_minimal
  timesteps: 50
  final_geometry_repair: false
  control_diagnostics: true
  screening:
    mode: "off"
```

精简模式保留 RFD3 网络、原始初始化分布、耦合噪声、联合固定界面/对称约束、
Euler 更新及状态投影。关闭 core、graph、route、mobility、capture、末端连续性
修正等可选控制。没有新增排斥势能、初始化先验或筛选阈值。
原来的 exact_mosaic 和 official_rfd3 默认行为保持不变。

`minimal_control.py` 定义最终策略，worker 在编译器参数合并后应用它。
CPU preflight 和实际 Hydra 命令共用同一解析函数；运行目录中的
`effective_sampler.json` 保存最终映射。sampler 构造器还会拒绝冲突配置，
防止直接调用原生入口时误开辅助控制。

## 原始结构和修复结构

`final_geometry_repair: false` 时，主输出是最后 Euler 状态经必要约束投影后的
原始生成结果，仍然独立审计。审计失败的输出仍保留。

设为 `true` 时，仅开启已有 peptide/covalent repair，不开启其他 guidance。
修复前坐标在最后 Euler 更新之后、任何末端 correction 之前复制，使用同一次
预测的原子身份导出为 `*_model_N_raw.cif.gz`。普通 `*_model_N.cif.gz` 保存最终
选定的输出，修复失败时可能回退；必须结合 applied/rollback 诊断解释。
主 JSON 分别包含 `raw_export_geometry_diagnostics`、
`final_export_geometry_diagnostics` 和 `raw_structure_file`，不能把二者合并统计。

## 归因诊断

`control_diagnostics: true` 记录初始化、去噪前、原始网络预测、runtime 投影/移动后、
实际执行的 graph/core/route 后、Euler 投影后及末端处理阶段。
未执行的模块没有记录，不把零次调用误解释成一个有效优化步骤。

每阶段包含：

- 生成 Cα 到对称轴的最小距离，作为孔道侵入的代理指标；不是完整原子半径孔径。
- 连续链段的净角度绕行和累计角度绕行；断序号会分段，轴上点记为未定义。
- 固定重原子及生成骨架原子之间的跨链小于 2 Å 原子对数。
- 相邻记录之间的坐标 RMS/max 位移，不做对齐；对比噪声态和去噪态须注意语义。
- 阶段记录次数、相邻阶段的主机时间和 CUDA event 时间。

每个结果 JSON 仅包含该骨架的几何记录；时间和调用次数属于整个 diffusion batch，
已标记为 shared_diffusion_batch，跨结果汇总时不能重复相加。

观察器不修改坐标，不抽取随机数。采样中缓存有限大小的 detached 副本，默认
上限 64 MiB / 1024 帧，结束后统一计算指标；不为每条指标在每步同步 GPU。
超限会记录 skipped_frames，不能将缺帧解释为正常。
现有 `MOSAIC_INTERFACE_TRACE_DIR` 仍可保存完整逐阶段坐标，但该旧诊断有同步和
磁盘写入开销。上述孔道/绕行代理也不能单独证明无链穿插或拓扑正确。

## 验证及比较边界

本地测试覆盖编译器覆盖顺序、非法任务拒绝、Hydra/preflight 一致性、真实采样
循环（使用确定性 CPU 假网络）的固定坐标/C3 保持、诊断开关的逐位坐标/RNG
一致性，以及 raw/final 导出隔离。公开 YAML 已通过真实输入编译和 CPU 特征预检。
这些不是 GPU 网络推理或结构质量验证。

后续 GPU 对照应冻结相同的界面、连接、长度和种子，比较 exact_mosaic、
exact_minimal 不修复、exact_minimal 修复三个条件；保留所有失败。
先用诊断寻找异常首次出现的阶段，再另跑关闭诊断的计时对照。
首轮不改变初始化和精度，不声称提速或质量改善已成立。
