---
name: pypto-emulate
summary: 从已验证的 control/profile/memory/latency artifacts 生成 strict sleep/timewarp plan，并执行请求级 5% 精度验收。
---

# PyPTO Emulate

本 skill 实现主流程阶段 4。backend 复用真实 serving、scheduler、PyPTO orchestration、a2a3 dependency/synchronization 和 request lifecycle；只替换有模型的 device data/compute child。

## Plan

```bash
python scripts/build_simulation_plan.py \
  --profile-manifest /path/to/profile_manifest.json \
  --model-manifest /path/to/kernel_model_manifest.json \
  --output /path/to/sleep-plan \
  --strict
```

builder 对每个 compiled callable 决定：

- `simulate`：所有可达 kernel shape 均有已验证 scalar duration；
- `preserve`：真实 control/synchronization primitive；
- `missing_model`：必须建模但无 coverage；
- `unreachable`：有 hash-bound 静态证明。

plan 只能从 `model-validation.strict_ready=true` 和匹配 runtime identity 生成。一个 callable 内的 kernel/subslot/physical resource按真实依赖聚合，但 duration lookup 仍是 shape-only scalar。不能按 rank/caller/site 选择时长。

## Sleep

sleep 使用真实 a2a3 和 CCEC replacement child，保留 TaskId、TensorMap、RAW/WAW、fanin/fanout、window、ACK/FIN 和 control output。replacement kernel 只实现 modeled causal delay及合法 control provider；weight/KV virtualization 必须保留 logical extent、allocation order 和 admission。

```bash
python scripts/run_sleep_a2a3_impl.py \
  --plan /path/to/sleep-plan/simulation_plan.json \
  --audit /path/to/run/audit.jsonl \
  --memory-profile /path/to/memory_profile.json \
  --memory-audit /path/to/run/memory-audit.jsonl \
  -- <serving command>
```

## Timewarp

用 `../pypto-timewarp/scripts/build_timewarp_plan.py` 从同一 strict sleep plan派生 causal timewarp。timewarp 只允许原生控制流 + modeled kernel frontier 推进虚拟时钟，不得使用 native wall、graph deadline、step wall、E2E residual、duration scale、人工补时或 zero-duration shortcut。

## Traffic acceptance

1. 冻结 model/plan 后编译 independent traffic contract。
2. adapter 将 materialized requests 投影为 exact traffic feature manifest，并用 `audit_traffic_plan_coverage.py` 运行 coverage preflight。
3. 在同一 physical topology 上执行 `native-A -> sleep -> timewarp -> native-B`。
4. 校验 lease、rank、exact completion、token count、finish reason、pending step/output 和 deadline。
5. 比较每个 case 及 mean/p50/p95/p99 的 TTFT/TPOT/E2EL。

所有绝对相对误差必须 `<=5%`；`output_tokens=1` 不计算 TPOT。完整 workload 和结论规则见 `../references/traffic-validation.md`。

formal traffic validation 由 schema-v2 workflow 的 `traffic-validation` stage 调用 model adapter、
`run_standalone_workload.py` 和 metric comparator；不允许用一个模型特有 launcher 作为通用入口。

## Fail Closed

以下任一情况不得启动或不得计入验收：

- model holdout 未通过；
- reachable compiled child/shape 缺失；
- mixed/ragged feature 无对应 control family；
- collective data/control 无法拆分；
- memory point 或 runtime identity 不匹配；
- control-output ABI 冲突；
- static reachability/source hash 漂移；
- external NPU process、lease change 或 rank count 异常；
- incomplete request、pending step/output、deadline overrun；
- 请求数据集参与过 duration fit。

具体采集和验证结果存放在 repository 外；本 skill 只保留 planner、launcher、validator 和合同。
