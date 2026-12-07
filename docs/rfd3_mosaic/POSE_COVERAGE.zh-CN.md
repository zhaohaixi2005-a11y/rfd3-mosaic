# 单 seed 的 pose 覆盖与批量运行

一个 task 对应一个冻结的起始 pose，`sampling.designs` 是该 pose 的 diffusion 轨迹数。
不同起始布局要创建不同 task。候选数量、选中布局数量、每布局轨迹数量分别记录；
已选数量不足时，总计划预算随实际 task 数量减少，不偷偷放宽硬检查。

## 单 seed 示例

保持现有 `input`、固定原子/配体选择和连接声明，在公开设计 YAML 中显式声明：

```yaml
sampling:
  seed: 42
  initial_pose:
    radius: {minimum: 20, maximum: 50}
    axial_offset: {minimum: 0, maximum: 0}
    orientation: {method: uniform_so3}
```

这里的 20–50 Å 只是显式示例探索区间，未经校准，不是软件推断的通用半径。
应按具体 seed 和 scaffold 长度声明适用区间；不提供 pose/radius 时，准备命令报错，
不会创造隐藏的半径先验。多个刚体可使用原有 `sampling.initial_poses`。

```bash
rfd3-mosaic prepare-poses seed_design.yaml --output-dir tasks \
  --n-pose-candidates 256 --n-selected-poses 32 --designs-per-pose 2 \
  --sampling-strategy latin_hypercube --selection coverage --seed 803

# 渲染正常任务执行计划，尚未运行生成或提交调度器。
rfd3-mosaic run-poses tasks/pose_tasks.json --profile my-profile.yaml --dry-run

# 真正执行时移除 --dry-run；每个 task 都复用现有 run 和 worker。
# rfd3-mosaic run-poses tasks/pose_tasks.json --profile my-profile.yaml
```

这些参数是建议的初始工程预算，不是实证最优值。准备阶段只运行 CPU 编译。
`run-poses --dry-run` 仍应用正常 run 的预检查和 profile/checkpoint 要求；
高阶设计可显式使用现有 `--defer-runtime-preflight`，将完整 runtime 检查交给 worker。

## 采样、选择和兼容

默认 Latin hypercube 对 radius、axial offset 和 Haar SO(3) 的三个单位输入分层。
旋转和平移作用于完整刚体，冻结后全原子、atom ownership 和编译拓扑必须回放一致。
`nearest_adjacent` 根据实际采样后姿态解析，不根据另一个随机姿态选邻居。

覆盖选择从全部必要几何检查通过且精确去重后的候选中开始，使用种子选择第一项，
再采用 farthest-first 分配预算。距离由声明区间归一化后的 radius、axial 和
完整 SO(3) 角距离构成；这是覆盖距离，不是 designability 总分。CPU 几何分数
仍完整记录，但没有先截取 top pool，也不用于覆盖选择的 tie-break。

默认只合并 all-atom 坐标、atom identity/ownership、interfaces、polymer links 和
source polymer paths 都相同的精确重复。不同取向、拓扑或坐标即使距离谱相近也保留。
首版不合并经过对齐、重标号或群动作才等价的布局，因此是保守去重。

旧 `--count`、`--candidates` 仍是新预算参数的别名。旧几何排序/距离谱阈值可显式选择：

```bash
rfd3-mosaic prepare-poses seed_design.yaml --output-dir legacy-tasks \
  --count 4 --candidates 32 --sampling-strategy random \
  --selection legacy_geometry --minimum-separation 1 \
  --diffusion-seed-mode paired
```

`--minimum-separation` 仅适用于显式 legacy selection，默认 coverage 不依赖它。
默认各 pose 的 diffusion RNG 占用互不重叠的区间；`paired` 显式使用同一 RNG 区间
进行姿态对照。一个 pose 内各轨迹仍共享冻结坐标，并使用 `seed + design_index`。

## 必要检查与排序项

准备阶段继续要求：跨刚体固定原子 hard clash 为零、required interface 满足、
linker 最大 contour 可达、显式 required objective 满足、全原子/身份/拓扑回放一致。
直线 chord 遮挡、terminal tangent、linker crowding 和可选 objective penalty
仍是记录/旧模式排序项。没有删除 compiler gate、修改模型、mobility 或科学阈值。
正常 run/worker 的额外 adapter/runtime/输出审计也保持原样。

固定 seed 的全部选择原子和配体保留，侧链冲突不能谎称可由后续 MPNN 消除。
当前编译 CIF 用 `.17g` 保留 float64 源坐标；新 compiler reference 在加载前
核验原子身份和声明框架，并保留 0.001 Å 科学阈值。冻结身份针对当前实际
编译坐标。旧三位小数版本的 pose hash 不能冒充当前版本的精确回放证据，
升级后应重新 prepare-poses；这也不代表 native float32 或导出具有无限精度。

SI 的 Rg/loop 筛选是骨架生成后的 cohort 筛选；upright/untwisted 的事后规律
不被加入初始硬 gate。生成 BB 的几何/化学与声明拓扑是主要评价对象，初始覆盖
选择本身不预测最终成功，也不授权 10k 轨迹。

## 分发账本和恢复

`pose_tasks.json` 保存候选、选择原因、transform、task/input 哈希、每 pose RNG 区间
及 requested/planned 轨迹预算。`run-poses` 在任何分发前校验整个 batch，逐 task
再次检查哈希，通过正常 CLI 分发全部选中项，使用独立 submission 目录。

账本状态包括 pending、dispatching、rendered、submitted、local_execution_completed、
failed、uncertain。submitted 只证明调度器接收；local_execution_completed 只证明
本地执行返回。科学通过状态仍由现有每次运行的结果审计判断。

```bash
rfd3-mosaic run-poses tasks/pose_tasks.json --profile my-profile.yaml --resume
rfd3-mosaic run-poses tasks/pose_tasks.json --profile my-profile.yaml --resume --retry-failed
```

resume 跳过已接收的 submission。retry-failed 只重试提交开始前的明确失败；提交后
丢失结果或进程中断会标 uncertain，不盲目重发，需核对原 receipt/调度器状态。
首次分发记录每个 task 解析后的 profile 路径/内容哈希、executor 和 checkpoint 路径/内容哈希，
覆盖显式 `--profile` 及 task.resources.profile 的默认选择。恢复在任何分发前重新比较身份；
即使参数路径相同，只要 profile 内容、backend 或 checkpoint 变化也拒绝恢复，旧账本保持原样。
每项分发及真正提交前再次核对；正常 renderer 的 resolved_config.yaml 也必须匹配冻结身份。
checkpoint 哈希只在同次调用、文件 device/inode/size/mtime/ctime 均未变化时复用，resume 重新计算。
缺少执行身份的旧账本不能自动补录当前身份后继续，须先核对历史 receipt；accepted/uncertain 不自动重发。
渲染账本和真实分发账本分开，避免 dry-run 后静默跳过真实执行。
POSIX 文件锁防止同一账本并发分发；本候选在 macOS/Linux 验证。

## 等预算对照

4×16、32×2、64×1 都计划 64 条轨迹，使用相同的 256 候选采样和其覆盖顺序，
不同对照的输出 root 分开。固定 input、长度、模型、mobility、guidance 和后筛规则，
记录实际可行/选中数量；首轮比较有效布局覆盖、BB 通过数、结构簇和 per-pose 通过率。
另做相同采样池、相同 selected 数量的 geometry-vs-coverage 对照，避免同时更改多个因素。
