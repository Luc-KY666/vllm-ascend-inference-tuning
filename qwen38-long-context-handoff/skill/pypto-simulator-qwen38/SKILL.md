---
name: pypto-simulator-qwen38
description: Qwen3.8-27B standalone TP2 serving 的 PyPTO simulator adapter、profile matrix 与 runtime bridge 实现路径。
---

# Qwen3.8-27B Simulator Adapter

本 skill 只描述模型特化实现。通用 profile、shape-only latency、holdout、sleep/timewarp 和 traffic acceptance合同由相邻 `pypto-simulator` 定义；这里不保存采集结果、误差或 accepted cell。

## Environment

```bash
export PYPTO_SIMULATOR_REPO=/path/to/vllm-ascend-inference-tuning
export QWEN38_REPO_ROOT=/path/to/Qwen3.8-27B
export PYPTO_SIMULATOR_WORKSPACE_ROOT=/path/to/pypto-simulator-workspaces/qwen38
source "$QWEN38_REPO_ROOT/activate-env.sh"
export PYPTO_MODEL_ADAPTER_PATH="$PYPTO_SIMULATOR_REPO/qwen38-long-context-handoff/skill/pypto-simulator-qwen38/qwen38_standalone_adapter.py"
export PYPTO_QWEN38_BATCH_SHAPE_IDENTITY=v2
```

standalone service使用自己的 Python 3.12、PyPTO/Simpler/PTOAS runtime；generic Python 3.11环境只运行离线 tooling/test。每次采集从 checkpoint digest、serving/PyPTO/Simpler/PTOAS commit、CANN和generated source重新构建 `runtime_identity`，不能依赖文档中的固定版本。

## Adapter Boundary

`qwen38_standalone_adapter.py` 提供：

- standalone `DistributedWorker` compile/submit hook；
- logical rank、program、phase、capture role和 callable identity；
- scheduler args到标准 batch/packed-row/query/position feature；
- FP32 packed decision control ABI；
- weight/KV/state/scratch/window/ring等 memory domain；
- rank-local virtual allocation lifecycle；
- sleep replacement/control output；
- `TensorParallelRunner.run_batch` step evidence；
- timewarp graph/step/output bridge。

通用脚本只通过 `PYPTO_MODEL_ADAPTER_PATH` 加载；不得添加 Qwen3.8 name branch。

## Program Inventory

matrix generator必须检查并按配置枚举：

- `target`：prefill/decode/mixed target；
- `draft`：speculative drafter；
- `zero`：request-local state初始化；
- `restore`：speculative reject恢复；
- `copy_pages`：KV COW；
- `resident_gather`、`resident_tail_update`；
- `prefix_restore`。

禁用某功能时仍需 source-hash-bound unreachable proof，不能从 plan静默删除 program。

## TP2 Collective

`target` 使用 distributed-window partial sum。adapter/exporter必须按 source/kernel inventory分类：

```text
reuse -> publish -> ready -> wait -> reduce -> release
```

- `publish`/`reduce` 等包含 remote store/load和归约的数据 child标记为 `modeled_data_work`，按 exact kernel-shape采 duration。
- reuse/ready/wait/release/credit/finish等同步 child标记为 `preserved_control_primitive`。
- 两个 logical rank都保留 DAG、signal、window lifecycle；rank不进入 scalar duration。
- 如果版本变化后 callable变为 opaque data+wait，strict plan fail closed。

每次 source identity变化运行自动分类审计，不能只靠 kernel name白名单沿用旧结论。

## Feature Matrix

控制流 categorical feature至少包含 program、phase composition、TP world size、MTP mode、sampling、prefix-cache mode和request bucket。numeric feature至少覆盖 effective batch、actual/allocated rows、query tokens、KV position/page、decision rows和communication shape。

profile matrix按以下边界生成：

- homogeneous prefill Q、chunk/tail与packed-row boundary；
- decode position/page boundary；
- mixed prefill/decode和ragged active rows；
- batch bucket与exit churn；
- TP data kernel message shapes；
- MTP verify/reject、prefix hit/COW和stochastic分支（启用时）。

请求 feature用于选择 control family；kernel duration lookup仍只能使用 kernel name和ordered input shapes。

`scripts/replay_scheduler_features.py` 可在不初始化 NPU 的情况下调用真实 scheduler 枚举 slot signature、allocated rows和decision rows。其输出固定为 `diagnostic_only`，只能规划 capture matrix；不得作为 native control、kernel duration、clean lease或acceptance evidence。

对并发 wave 使用 `--admission-target 2 --admission-repeat` 时，可显式设置 `--admission-stabilization-seconds` 收齐同一零偏移 wave。默认值为 0，不改变普通运行；stabilization 只决定 scheduler 功能分派，不能进入 scalar duration identity。formal traffic 必须在 native/sleep/timewarp 三种模式使用相同值。

## Control Output

greedy decision是 rank-local FP32 packed record。adapter必须从 generated program/host consumer提取 exact shape、field、padding、rank shard和status约束，再生成 timing-only合法值。不能猜测为通用 `int32 sampled_ids`。rank-specific record只影响功能，不得改变 duration。

## Memory

分类至少覆盖 TP weight bank、K/V page pool、conv/recurrent state、target/draft scratch、resident buffers、prefix mirrors/COW、communication windows/signals、ring heap、staging和native margin。logical/physical ledger分离，所有 bytes和lifecycle由 runtime identity绑定；不在 skill中硬编码采集结果。

## Expansion

对每个新 topology/shape/lifecycle：

1. 生成 control family和kernel-shape diff；
2. 只采新增 cells，每个 baseline至少三个独立 clean workload；
3. 保留双 rank sidecar、deps、source hash和lease；
4. 独立 holdout验证 latency/critical path；
5. 重做 reachability、memory和collective audit；
6. 构建 ragged/mixed/arrival traffic set；
7. 执行 adjacent native/sleep/timewarp bracket；
8. 未通过 5% 或 coverage miss时保持 fail closed。

ABI和hook细节见 `references/adapter.md`。具体实验结果只写到 repository 外。
