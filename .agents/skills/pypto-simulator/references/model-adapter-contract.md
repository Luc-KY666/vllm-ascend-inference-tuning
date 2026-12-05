# 模型 Adapter 契约

通用脚本不添加模型名判断。模型差异通过独立 model skill、adapter module、profile metadata和manifest extension表达。

## 职责

adapter必须提供：

- serving command、request/tokenizer和metric bridge；
- checkpoint/runtime/toolchain identity；
- program/phase/capture role/lifecycle枚举；
- scheduler/runtime args到标准 feature映射；
- task/kernel到 semantic tensor role；
- exact memory allocation/materialization分类；
- control-output ABI和timing-only provider；
- topology placement、collective data/control分类；
- shared runner或standalone compile/dispatch/step/output hooks；
- 模型 profile matrix和traffic case生成规则。

adapter不得改变 task interception boundary、operator identity、schema、strict coverage、holdout隔离、sleep/timewarp语义或 5% acceptance门禁。adapter只可通过通用 `kernel_latency_context(kernel_name, runtime_features)` extension声明真实 value-dependent kernel；返回值必须是从 exact runtime values无损投影的最小 JSON object。

## 加载

shared runner可通过：

```bash
export PYPTO_MODEL_RUNNER_MODULE=package.model.runner
export PYPTO_MODEL_RUNNER_CLASS=RunnerClass
```

standalone stack通过：

```bash
export PYPTO_MODEL_ADAPTER_PATH=/absolute/path/to/adapter.py
```

缺 adapter或hook时 fail closed。通用 hook不得 import具体 serving repository。

## Metadata

```json
{
  "model": {"family": "example", "model_id": "example-1"},
  "runtime_identity": {},
  "programs": [
    {
      "name": "decode_program",
      "phase": "decode",
      "capture_roles": ["request_decode"],
      "control_features": ["active_batch", "kv_position", "dtype"]
    }
  ],
  "tensor_roles": ["weight", "kv_cache", "control", "window"],
  "control_outputs": [
    {"name": "token_record", "abi": "adapter-defined", "provider": "adapter"}
  ],
  "memory_domains": [],
  "collectives": []
}
```

exact memory不能由参数量、四舍五入日志或allocation size阈值猜测。unknown allocation保留真实执行或拒绝。

## Topology

`TP/DP/EP world size > 1` 时，每个 program声明 placement、expected ranks、sharded/replicated tensor、collective和output owner。placement可为 `all_ranks`、`rank_subset`、`leader_only`，但必须来自真实 host orchestration和tensor placement；process/device数量本身不是 topology evidence。

leader-only只适用于设计上的 owner program，不能掩盖缺失的 model parallel dispatch。跨节点还需声明node/rank mapping、transport和collective message shapes。

## Feature 与性能分离

control feature可包含 program、phase、batch、Q/P、KV page、routing和rank placement，用于选择 control family。performance operator identity固定为 `(kernel_name, ordered_input_shapes)`。普通 kernel只按该 identity选择 duration；adapter注册的 value-dependent kernel还必须 exact命中 `kernel_latency_context`。adapter一旦为查询返回 context，旧式 unconditioned model不得作为 fallback，shape/context interpolation也不得启用。rank-specific control output允许，rank-specific duration context禁止。

## Collective

adapter将 callable分类为 modeled data work、preserved control primitive或 opaque。opaque collective strict fail closed；不得把其整体 wall time作为 scalar kernel duration。

## MoE

MoE adapter额外提供 router ABI、top-k、expert placement、per-expert token shape、capacity/drop/padding、dispatch/combine all-to-all、shared/local/remote expert和skew workload generator。routing decision只驱动控制分派；只有产生的 ordered input shapes影响 duration lookup。

## Workload 矩阵

matrix必须覆盖 prompt/output、batch/concurrency、KV/page、prefill/decode/mixed、dtype、topology/collective和条件生命周期。baseline kernel-shape cell至少三个独立 workload；train/holdout/traffic在采集前隔离。

## 文件边界

每个模型使用独立 skill：`SKILL.md`、`adapter.py`、`references/adapter.md`和必要 scripts。只保留实现路径、ABI和矩阵规则；采集结果、误差、accepted cell、artifact路径和设备状态存放在 repository 外。
