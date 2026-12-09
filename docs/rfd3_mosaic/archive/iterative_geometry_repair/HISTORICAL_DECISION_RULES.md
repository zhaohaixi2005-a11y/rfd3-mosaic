# Historical implementation — not executable in the current product

### 22.3 最终几何可行性修正

触发条件：启用 generated polymer continuity，且已构造 scaffold topology。
作用阶段：最后一次扩散更新之后、最终 graph packing polish 之前。
只平移生成残基的原子，固定残基步长为零，每次候选再经过原来的精确固定/对称投影。

按现有拓扑定义三个违反量集合，固定–固定对不作为优化对象：

```text
v_CA(i,j)   = max(0, clash_distance - ||CA_i-CA_j||)
v_seg(a,b)  = max(0, 1 Å - distance(segment_a, segment_b))
v_bond(i,j) = max(0, abs(||CA_i-CA_j|| - target_CA_distance) - tolerance)
F(X) = sum_categories sum_pairs v(X)^2
```

CA 默认阈值 3.2 Å；连续性使用该次 sampler 的实际 target/tolerance。
线段这里使用 1 Å 的近交修正目标，**不改变**常规 guidance 的 3.2 Å 线段排斥项或最终审计。
这是几何可行性目标，不是分子力场。不能以 Cα 满足条件推断全原子肽键几何或无缠绕。

将原子梯度按 token 求和，对固定 token 清零；令最大 token 梯度范数为 G，
以 `delta_token = -maximum_token_step * gradient_token/G` 提案。
默认每轮最多 0.2 Å，沿用 5 次回溯和 0.5 收缩；最大轮数使用
`generated_polymer_continuity_iterations`。G 非有限或 ≤1e-12 时停止。
每轮接受必须同时满足：

1. 投影后坐标有限，`F_after < F_before - 1e-10`。
2. 对每一类违反量，平方和不增加超过 1e-10，最大值不增加超过 1e-6 Å。
3. 每一个原本满足约束的 pair（v≤1e-6 Å）在候选中仍满足该容差。

已违反的 pair 可在**同类别总平方和和最大值均不恶化**的条件内变化；
这与常规 guidance 的逐 pair 不恶化规则不同，目的在于允许修复已出现的坏几何。
不允许用新碰撞换取断链改善，也不允许用一类违约恶化换另一类改善。
梯度退化、回溯无可接受步长、全部满足容差或预算用完就停止。
未修好的违反量继续记录，最终审计仍按原门槛判定。

证据位于 `generated_polymer_continuity_diagnostics.geometry_restoration`：
包含每类初始/最终违反数量、最大值、平方和，以及各轮回溯的接受条件。
该记录与后续 continuity 的 `steps` 分开，不能把一次最终修正误报为逐步扩散投影。

