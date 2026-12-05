---
name: pypto-profile
summary: 发现 PyPTO 执行面，采集 duration-free 控制流、kernel-shape duration、memory 和 traffic evidence，并生成可审计 manifest。
---

# PyPTO Profile

本 skill 实现主流程阶段 1 和 2。采集单位是 outlined simpler child/kernel dispatch，不是 ACLNN、DSL statement、整个 request wall time或 physical SPMD block。

## 阶段 1：执行面发现

1. 固定 model/checkpoint/runtime/toolchain/topology identity。
2. 通过 adapter 枚举 serving program、phase、lifecycle、scheduler feature、tensor role、control output 和 collective。
3. 运行轻量 native discovery，获取每个 rank 的 compiled child、task/dependency、kernel identity、resource shape 和实际 feature。
4. 导出 duration-free control manifest；duration profile 必须与它分离。
5. 对 compiled but unexecuted child 运行静态 reachability audit。

shared `pypto-serving` 使用 `run_serving_profile.py`；standalone runner 通过 `PYPTO_MODEL_ADAPTER_PATH` 使用 `run_standalone_workload.py`。通用 launcher 不按模型名分支。

## 阶段 2：矩阵与 duration

先按 `../references/profile-matrix-design.md` 生成 shape suite，再逐 cell 采集。每个 baseline cell至少三个独立 clean native workload；一次 dispatch 中多个 layer/task 不能增加 workload count。

采集输出分为：

- `profile_manifest.json`：control DAG、feature、kernel identity、provenance，无性能预测；
- `kernel_profile.json`：原始 scalar kernel duration observations；
- `coverage.json`：compiled、executed、modeled/preserved/missing 对照；
- `collection_run.json`：环境、lease、rank、ordinal、source hash 和完整性。

性能 operator identity 固定为：

```text
(kernel_name, ordered_input_shapes)
```

`ordered_input_shapes` 只取按参数 index排序的 INPUT/INOUT shape。普通 kernel每个 identity只有一个 scalar distribution。若 adapter的 `kernel_latency_context()` 为特定 value-dependent kernel返回 logical-work context，exporter在同一个 operator identity下记录 exact context point；context不允许使用 caller、program、rank、task/site或调用位置，也不得从请求标签猜测。

## 通信

profile/export 必须把 collective child 分类为：

- data work：remote load/store、reduce、all-to-all dispatch/combine，可采 duration；
- control primitive：wait/ready/notify/release/credit/barrier，保留语义但排除动态等待 duration；
- opaque：无法拆分 data 与 wait，strict coverage 失败。

rank-specific control output 可以影响功能分派，不能影响 scalar duration。

## Memory

memory evidence 独立于 kernel profile。使用 `run_memory_evidence.py` 采集 exact operation point 和 lifecycle：weight、KV、scratch、communication window、ring、staging、cache/COW、materialization。每个 operation point同样要求独立 workload 和 runtime identity；未测外推拒绝。

## Traffic

traffic 工具只定义最终请求数据集，不参与 duration fit：

```bash
python scripts/compile_traffic_contract.py --manifest workload.json --output contract.json
python scripts/materialize_standalone_traffic.py \
  --contract contract.json --case CASE --requests-output requests.json \
  --prompt-token-id TOKEN_ID --model MODEL_ID
```

contract 固定 seed、arrival、shape、completion 和 topology。ragged input/output、wave exit churn、fixed-QPS、Poisson、burst 和 trace replay都应先物化为 deterministic requests。

## Fail-closed 条件

- rank/lease/DFX sidecar 不完整；
- duration 与 dispatch identity 无法关联；
- kernel input 参数顺序未知；
- control primitive wall time 混入 performance sample；
- workload_id 重复冒充独立采集；
- feature/control ABI或 value-dependent latency context依赖猜测；
- compiled child 无 modeled/preserved/unreachable 分类；
- topology 或 environment identity 漂移；
- artifact 空间不足。

## 主要脚本

- `install_serving_profile_hook.py`：shared runner hook；
- `run_serving_profile.py`：shared serving capture；
- `run_standalone_workload.py`：standalone capture/workload；
- `export_runtime_profile.py`：导出 normalized/separated manifests；
- `migrate_scalar_kernel_profile.py`：旧 observation 匿名迁移到 scalar contract；
- `build_traffic_evidence.py`：聚合独立 native traffic evidence；
- `unattended_dynamic_discovery.py`：dynamic traffic discovery；
- `run_memory_evidence.py`：memory operation/lifecycle evidence。

迁移只允许保留真实 scalar duration 与非控制 provenance；不得恢复 block identity 或把旧 task/site 变成性能 key。
