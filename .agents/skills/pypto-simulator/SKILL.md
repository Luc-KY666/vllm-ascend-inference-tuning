---
name: pypto-simulator
description: 为任意 pypto-serving 模型设计 profile 矩阵、拟合并验证 kernel-shape 延迟模型、生成 strict sleep/timewarp simulation，并在代表性请求数据集上完成 5% 精度验收。
---

# PyPTO Simulator

本 skill 的目标来自 `target.md`：对任意模型、拓扑和负载，优先保证 sleep/timewarp 的 TTFT、TPOT、E2EL 相对 native 误差不超过 5%；在精度成立后再优化 timewarp 加速比。

用户提出“为某模型生成 simulation”“扩展 simulation 到新长度/拓扑/流量”或“启动 sleep/timewarp”时，按下面四个阶段执行。不得从单个固定请求直接跳到 bundle。

## 主流程

```text
1. 发现执行面并采集控制流
   -> 2. 设计输入矩阵并采集 kernel duration
   -> 3. 用独立 holdout 验证延迟模型
   -> 4. 在请求数据集上做 native/sleep/timewarp 验收
```

### 1. 发现执行面并采集控制流

1. inspect serving、checkpoint、PyPTO/Simpler/PTOAS/CANN、TP/DP/EP topology 和 scheduler。
2. 枚举 prefill、decode、sampling、collective、memory、cache、MoE routing/expert 等 program/lifecycle。
3. 建立 topology contract、tensor role、control-output ABI 和 runtime feature extractor。
4. 对每种 control-flow family 获取 clean native dispatch，导出 duration-free `profile_manifest.json`。
5. 对未执行 compiled child 提供同 shape 的静态不可达证明；不能证明则 fail closed。

实现入口：`pypto-profile/SKILL.md`。模型差异按 `references/model-specialization.md` 抽取到独立模型 skill；通用代码禁止按模型名分支。

### 2. 设计输入矩阵并采集 kernel duration

矩阵不是请求长度的笛卡尔积，而是会改变 kernel name 或 ordered input shapes 的边界集合：

- prefill chunk、tail、tile、page 和 bucket 边界；
- decode KV/page position；
- active batch、packed rows、dtype/quantization；
- TP/DP/EP collective message shape；
- MoE top-k、每 expert token count、capacity/drop/padding 和 all-to-all message shape；
- cache hit/miss/COW、speculative branch 和其他会改变 program 的生命周期。

每个 baseline kernel-shape cell 至少来自三个独立 clean native workload。导出 separated `kernel_profile.json`。operator identity 固定为：

```text
(kernel_name, ordered_input_shapes)
```

普通 kernel由该 identity直接映射 scalar duration distribution。若 kernel 的真实循环边界依赖输入值，adapter可为该 operator声明 exact `latency_context`；每个 context point同样要求三个独立 workload，且只允许 exact lookup。context不改变 operator identity，未采 context必须 fail closed。

caller、program、rank、task/site、请求标签、block index 和调用位置只能作为 provenance，不能冒充 latency context。详见 `references/profile-matrix-design.md`。

### 3. 验证延迟模型

先划分 train/holdout，再拟合；不得把 holdout 或端到端误差回填模型。

必须检查：

- exact kernel-shape coverage、独立 workload count、signature conflict；
- per-cell absolute/signed error；
- duration-weighted absolute error和 signed aggregate error；
- control-flow DAG critical-path error；
- rank/caller/site independence；
- estimator 稳定性、温度/环境漂移和未见 shape 的 fail-closed 行为。

只有独立 holdout 通过后才能生成 strict plan。exact kernel-name estimator override 必须来自 profile distribution。普通 kernel最终 lookup只由 kernel name和ordered input shapes决定；adapter注册的 value-dependent kernel还必须 exact命中已测 `latency_context`，不得插值或外推。实现入口：`pypto-latency-model/SKILL.md`，判定规则见 `references/latency-model-validation.md`。

### 4. 请求数据集精度验收

数据集必须独立于 duration fit，并覆盖：

- short/medium/long input 与 output；
- 同批次 ragged input/output 和 wave exit churn；
- serial、wave、fixed-QPS、Poisson、burst/on-off、trace replay；
- dynamic batching、KV page boundary、不同并发和目标 topology；
- 模型特有的 MoE skew、cache、speculative 或通信场景。

每个 admitted case 在同一物理 topology 上执行：

```text
native-A -> sleep -> causal timewarp -> native-B
```

所有 case 及全局 mean/p50/p95/p99 的 TTFT、TPOT、E2EL 绝对误差都必须 <=5%。`output_tokens=1` 不定义 TPOT。lease 污染、缺 completion、token/finish lifecycle 错误、deadline overrun 或 coverage miss 均使证据无效。详见 `references/traffic-validation.md`。

## 自动化

用户入口是 `scripts/pypto_simulator.py generate`。schema-v2 workflow 必须包含：

```text
inspect -> matrix -> profile -> export -> fit -> model-validation
inspect -> memory
profile -> reachability
model-validation + memory + reachability -> sleep-plan -> timewarp-plan
sleep-plan + timewarp-plan -> traffic-validation -> acceptance -> bundle
```

每个 stage 输出小型 manifest 和 SHA256，可恢复但不能跳过失效依赖。完整规则见 `references/automation.md`。

生成后只从 hash-bound `simulation_bundle.json` 启动：

```bash
python scripts/pypto_simulator.py launch --bundle /path/to/simulation_bundle.json \
  --mode sleep --output /path/to/run
python scripts/pypto_simulator.py launch --bundle /path/to/simulation_bundle.json \
  --mode timewarp --output /path/to/run
```

## 不可违反的合同

- simulation 分控制流层和 kernel 性能层；只采集 kernel 性能。
- 同一 kernel-shape cell 的 scalar duration 在 rank、caller、program、task/site 间一致。
- 通信数据 kernel 可建模；wait/notify/credit/ACK 等控制 primitive 保留真实同步语义，不把动态等待拟合为 kernel duration。
- 未知 shape、unmodeled child、opaque collective、memory identity 漂移和非法外推一律 fail closed。
- 不得用 native wall timing、graph deadline、step timing、E2E residual、duration scale 或人工补时校准 causal timewarp。
- timewarp 精度优先于加速比。

## 长上下文

几十 k token 不能从短上下文直接外推。必须启用 chunked prefill，并对 chunk/tail、KV page boundary、decode position、collective message shape和长 decode 累积误差建立分层矩阵。现有 exact-only模型只有在长上下文仍复用已测 exact kernel-shape时才能直接复用；出现新 shape/kernel/control family 必须补采。详见 `references/long-context.md`。

## 文件边界

- `pypto-profile`：执行面发现、control-flow/kernel/memory/traffic evidence；
- `pypto-latency-model`：shape-only fit 和独立 holdout；
- `pypto-emulate`：strict plan、sleep 和 E2E validation；
- `pypto-timewarp`：causal virtual time；
- `references/`：仅通用实现合同；
- 独立模型 skill：仅模型 ABI/bridge/矩阵构造方法；
- 本机采集结果、误差表、artifact 路径和实验日志：放在 skill/repository 之外，不推送远端。
