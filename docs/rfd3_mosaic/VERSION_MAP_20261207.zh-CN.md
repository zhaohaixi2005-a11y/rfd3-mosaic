# 本地与 GitHub 版本对照：2026-12-07

## 这是什么版本

`research/mosaic-v2-minimal` 是本地当前源码的研究快照，加上 V2.0/V2.1 改动。
它不是所有远端实验分支的合并版，也不是已完成 GPU 验证的生产版本。
GitHub 默认分支仍是 `production`；访问仓库首页、直接 clone 后不切分支，
不会自动得到本版本。

本次代码基准：

- `0db7c38648748a17a8ee32944ebf3a24aeba4b43`：原本地主目录 HEAD。
- `9a81d1bef24b79ac16bdfc82f0cba7ec56d4fcfd`：保留原本地 178 个文件变化的快照，
  含未提交修改和未跟踪源码/测试；不是 178 个独立完成的功能。
- `f586caab64c31078df9b4cd9c575144ddc1a5eb1`：V2 精简控制与阶段诊断，13 个文件变化。
  下表固定比较到这个代码提交；其后的版本说明提交不计入表内。

原本地目录没有被 reset、切换分支或覆盖。独立旧实验目录
`backbone-quality-20261125` 的 HEAD 为 `04badb8`，另有 6 个未提交/未跟踪路径；
这些额外原型不在本分支中，也不在此次 V2 验证范围内。

发布时沿用 GitHub `refactor/product-core-v1` 已有的 `mosaic-release.yml` 工作流，
没有发布本地历史中的 CI 改动；当前 OAuth 凭据不具备 workflow 写权限。
这项发布调整不改变上述被测 Python 源码或输入配置。

## GitHub 分支差异

本表来自实际 fetch 后的 Git 对象比较，而非网页更新时间。
“独有提交”是提交图差异：同一修改可能已被另一方复制进快照，因此不能把数字解释成
缺失功能的数量，也不能把所有分支排成一个简单的版本序列。

| GitHub 分支 | 核对的 HEAD | 远端独有提交 | V2 独有提交 | 文件内容不同数 |
| --- | --- | ---: | ---: | ---: |
| `production`（默认） | `551a901` | 0 | 150 | 500 |
| `refactor/product-core-v1` | `36c287c` | 3 | 4 | 82 |
| `perf/validated-fp32-20261102` | `1d997cc` | 5 | 4 | 91 |
| `perf/cpu-validated-guidance-20261102` | `9831fc3` | 8 | 4 | 96 |
| `feat/hoyeung-lhd101-c3-initializer` | `d8d803f` | 9 | 4 | 100 |
| `fix/mosaic-source-snapshot-root` | `834b9d4` | 4 | 4 | 81 |

另两个历史分支 `feat/interface-seed-compiler` (`86cde80`) 和
`snapshot/validated-mosaic-2026-08-05` (`f63c6b0`) 的提交均是 V2 的祖先。

## 已确认的具体信息差

1. **远端 Ho-Yeung 初始化尚未合入本地 V2。**
   `d8d803f` 有 `src/rfd3_mosaic/hoyeung_initialization.py`、专用文档、BSD notice
   和测试；本分支没有这些文件。远端将 `prepare-poses` 改为 LHD101/C3 专用入口；
   本地保留通用 pose 准备入口并增加 `run-poses` 和运行台账。
   本地的 `hoyeung_ca_rigid.py` 是另一项采样中刚体控制实现，不能当作上述初始化
   代码已合入的证据。后续整合应保留通用入口并明确选择初始化策略。

2. **远端有本地缺少的性能实现。**
   远端 `chunked_pairwise.py` 已把固定位置 pair embedding 按最多 128 个 query
   批量计算；本地仍有逐 motif 原子的循环。远端还包含 `scalar_metrics.py`、
   `topology_index_cache.py` 及相关等价性验证脚本；本地没有这些模块。
   这说明本地不是性能分支的完整超集，不能把此前任何性能分支的速度计到 V2 上。
   远端性能文档也明确区分 CPU 等价性与未测量的整版 GPU 加速。

3. **依赖声明也有分叉。**
   远端声明 `atomworks[ml]>=2.2.0,<3` 和直接依赖 `hydride>=1.2.3`；
   本地快照仍是 `atomworks[ml]>=2.1.1`，没有直接声明 hydride。
   本次测试使用已有本地环境，不是全新环境安装验证。

4. **部分修复虽然提交不同，内容已相同。**
   `834b9d4` 加入的 `.project-root` 源码快照标记已在本地；
   `source_snapshot.py` 及其测试与该远端分支相同，无需重复应用同一修复。

5. **本地独有内容现在通过本分支发布。**
   包括后续采样/几何处理、固定原子与导出审计、批量 pose 调度及测试快照，
   以及这次 `exact_minimal`、最终配置覆盖策略、阶段观察器和 raw/final 分开导出。
   发布不等于这些历史功能都经过了本轮全面验证；V2 验证范围如下。

## V2 验证边界

- 124 项 CPU 回归测试通过，另有 23 个 subtest；8 条 Hydra 配置搜索路径警告。
- 随后 15 项导出/诊断专项检查通过，与前述回归有重叠，不能相加当作独立样本数。
- 公开 `minimal_c3.yaml` 已通过真实输入编译、原生特征预检及 sampler 构造检查。
- 采样数值回归使用确定性 CPU 假网络，不是完整 RFD3 GPU 推理。
- 本版没有 GPU 生成作业、吞吐测量或结构质量改善结论。
- 无新筛选阈值；示例关闭 screening，全部生成尝试及审计结果需保留。

配置和输出语义见 [V2 使用说明](MOSAIC_V2_MINIMAL.zh-CN.md)。

## 其他服务器如何读取相同代码

用独立目录，避免覆盖正在运行的源码和结果：

```sh
git clone --branch research/mosaic-v2-minimal \
  https://github.com/zhaohaixi2005-a11y/rfd3-mosaic.git rfd3-mosaic-v2
cd rfd3-mosaic-v2
git rev-parse HEAD
# 需要重放本轮被测代码时，固定到该提交：
git switch --detach f586caab64c31078df9b4cd9c575144ddc1a5eb1
```

GitHub 发布只让源码可获取，不会自动部署到 LMU/LRZ，也不会启动作业。
模型权重、集群登录配置、运行队列、完整结构数据和工作区外的审计材料不随源码推送。
服务器实际运行版本仍需记录 commit、输入哈希、最终 sampler 配置和作业回执。

后续应在另一个整合版本中逐项移入已确认缺失的初始化/性能/依赖改动，保留本次
`f586caa` 对照；不能直接以远端旧文件覆盖整份本地 sampler。若合入性能实现，
GPU 原版/精简对照应使用相同的模型算子与精度，再分别测诊断开启和关闭的情况。
