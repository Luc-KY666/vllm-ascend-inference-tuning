---
name: pypto-timewarp
summary: 在真实 PyPTO/a2a3 控制流上，用已验证 kernel-shape duration 的 causal frontier 推进虚拟时间。
---

# PyPTO Timewarp

Timewarp 与 sleep 共享 control/profile/memory/latency plan，不是另一套性能模型。它保留真实 serving、scheduler、orchestration、dependency、window、ACK/FIN 和 request lifecycle，仅把 modeled device work 映射到因果虚拟时间。

## 输入

只接受：

- `backend=a2a3`；
- `strict_ready=true` 且 `runtime_stub_ready=true` 的 sleep plan；
- 已通过独立 holdout 的 scalar kernel-shape model；
- 完整 task predecessor、callable aggregation、resource shape 和 control-output mapping；
- 匹配的 runtime/memory/topology identity。

## 构建

```bash
python scripts/build_timewarp_plan.py \
  --sleep-plan /path/to/sleep-plan/simulation_plan.json \
  --output /path/to/timewarp_plan.json
```

builder 从 task dependency、callable 内 kernel duration、AIC/AIV/MIX resource和跨 rank control edge 计算 deterministic causal frontier。每个 logical block使用同一 `(kernel_name, ordered_input_shapes)` scalar duration；rank只影响 placement和 control output。

缺 predecessor、cycle、callable model、resource mapping、collective edge 或 feature family时 fail closed。

## Runtime

```bash
python scripts/run_timewarp_simulator.py \
  --plan /path/to/timewarp_plan.json \
  --memory-profile /path/to/memory_profile.json \
  --telemetry /path/to/run/telemetry.jsonl \
  --trace /path/to/run/trace.jsonl \
  --snapshot /path/to/run/snapshot.json \
  -- <serving command>
```

TimeKeeper 使用共享 monotonic virtual offset：

1. scheduler step 开始时登记 request/control state；
2. 每个真实 distributed program完成后提交对应 modeled graph frontier；
3. graph causally完成后推进 step/output timestamp；
4. terminal completion 前检查 pending graph/step/output 为零。

## 禁止的 timing source

- native child/task/graph/request wall time；
- graph deadline 或 scheduler step wall；
- TTFT/TPOT/E2EL residual；
- 按 workload、rank、caller、site 调整 duration；
- duration scale/bias、人工补时；
- zero-duration stub 冒充 modeled work。

native timing只能用于最终 validation。

## 通信

可独立测量的 communication data kernel进入 scalar model；wait/notify/ready/release/credit/barrier 保留真实控制语义。opaque collective 若无法拆分 data work 和 dynamic wait，timewarp plan拒绝生成。

## 验收

必须与 sleep 使用相同请求数据集，并在 adjacent `native-A -> sleep -> timewarp -> native-B` bracket中验证 TTFT/TPOT/E2EL。每个 case和 mean/p50/p95/p99 绝对误差均 `<=5%`；精度未通过前不评价加速比。

snapshot/trace 至少证明：无 deadline overrun、无 pending step/output、无 unknown graph、所有 modeled callable执行且没有 unmodeled execution。结果文件存放在 repository 外。
