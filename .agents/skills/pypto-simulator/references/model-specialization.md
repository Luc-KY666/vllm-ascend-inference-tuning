# 模型特化抽取

## 原则

通用 simulator 只消费 schema、manifest 和 adapter hooks。模型 skill 描述如何生成这些输入，不复制通用 profile/fit/validation 算法，也不保存实验结果。

以下情况需要模型特化：

- serving 启动、request/tokenizer 和 checkpoint identity；
- program/phase/lifecycle 枚举；
- scheduler args 到标准 feature 的映射；
- tensor role、allocation domain 和 memory lifecycle；
- control-output ABI 与合法 timing-only provider；
- collective protocol 的 data/control 拆分；
- shared runner 与 standalone runner hook；
- profile matrix 的模型边界生成；
- metric 提取和 exact completion 判定。

## 模型 skill 必须提供

```text
SKILL.md
  source/runtime identity 的获取方法
  environment/bootstrap
  adapter hook 边界
  profile matrix generator
  strict unsupported behavior
adapter.py
  metadata/feature/control/memory/runtime bridge
references/adapter.md
  ABI、program、collective 和 lifecycle 实现细节
scripts/
  仅模型特有的矩阵/request/launcher helper
```

不得包含：具体采集次数、误差数值、accepted/rejected cell、artifact 绝对路径、实验日期或当前设备状态。这些写到 repository 外的本机 results 目录。

## Dense 模型

至少抽取：

- prefill/decode/sampling program；
- attention、MLP、KV 和 logits/control tensor role；
- TP sharding 与 collective；
- batch/packed rows/Q/KV position/page feature；
- greedy/stochastic output ABI。

## MoE 模型

DeepSeek 类 MoE 还需抽取：

- router/top-k program 和 routing output ABI；
- expert id 到 EP rank/node 的 placement；
- token dispatch/combine collective；
- 每 expert token count、capacity、padding/drop；
- local/remote expert work 和 shared expert；
- all-to-all message tensor shape 与 synchronization primitive；
- expert weight materialization/offload（若存在）；
- routing skew workload generator。

Router decision 可以作为 control output 驱动功能分派，但不得直接选择 scalar duration。不同 routing 只有在产生不同 ordered input shapes 时才影响 kernel lookup。

## Collective 分类

每个 collective callable 标记：

- `modeled_data_work`：独立可测的 remote load/store、reduce、all-to-all data movement；
- `preserved_control_primitive`：wait/ready/notify/release/credit/barrier；
- `opaque_collective`：无法拆分 data 与 dynamic wait。

前两类分别进入 scalar model和真实控制流。第三类 strict fail closed，直到 runtime 暴露可测 data child 或独立通信模型。不能把 opaque callable 的总 wall time当作 kernel duration。

## Review 清单

1. 通用目录内是否出现模型名判断？
2. duration lookup 是否只依赖 kernel name 和 ordered input shapes？
3. rank-specific 信息是否只用于 placement、control output 和 provenance？
4. 所有 conditionally reachable program 是否枚举？
5. mixed/ragged、cache、speculation、MoE skew 是否有矩阵生成规则？
6. 结果性内容是否全部留在 repository 外？
