# 请求数据集验证

## 数据集与 fit 隔离

请求数据集在 latency model 冻结后生成并 hash-bound。它验证 scheduler、dynamic batching、control flow、communication overlap 和 request lifecycle，不参与 duration fit。

至少包含四层：

1. **point**：单请求或同质 batch，定位 exact shape。
2. **ragged batch**：同一步内 input/output 不同，触发 mixed prefill/decode 和 exit churn。
3. **arrival process**：wave、fixed-QPS、Poisson、burst/on-off、trace replay。
4. **stress/lifecycle**：高并发、KV page boundary、cache、preemption/cancel、模型特有分支。

长度必须覆盖 short/medium/long 和 profile 边界两侧。`examples/mixed-length-dynamic-batching.json` 与 `examples/random-length-high-load.json` 仅是 contract fixture，不是精度证据。

## 编译和物化

```bash
python pypto-profile/scripts/compile_traffic_contract.py \
  --manifest workload.json --output traffic-contract.json
python pypto-profile/scripts/materialize_standalone_traffic.py \
  --contract traffic-contract.json --case CASE \
  --requests-output requests.json --prompt-token-id TOKEN_ID --model MODEL_ID
```

traffic contract 固定 seed、arrival、request shape、topology 和 completion requirement。adapter 把 abstract token length 转为 exact token IDs，并证明实际 token count；不能依赖 tokenizer 猜测。

## Coverage 预检

在启动 simulator 前，adapter 必须把 materialized requests 和 scheduler policy 投影为完整的
`pypto_traffic_feature_manifest`（每项包含 `case_id`、runtime `program` 和 exact `features`）。然后执行：

```bash
python pypto-emulate/scripts/audit_traffic_plan_coverage.py \
  --plan simulation_plan.json \
  --traffic-feature-manifest traffic-features.json \
  --output traffic-plan-coverage.json
```

该静态审计验证 exact control family；之后再从 projected feature 推导并检查：

- control-flow family lookup；
- reachable compiled child inventory；
- kernel-shape model lookup；
- memory/admission lookup；
- output-length 对 decode position/page 的覆盖；
- topology/collective shape lookup。

任一 miss 时输出最小补采矩阵并终止。固定长度 plan 不能用于 mixed/ragged dataset。

## Formal bracket

每个 case 在同一 physical topology、同一环境和 clean lease 上执行：

```text
60 s empty-device preflight
native-A
sleep
timewarp
native-B
```

外部设备进程只观察和等待，不 kill/reset/takeover。每个 leg 要求唯一稳定 PID set、expected rank count、exact completion、无 contamination、无 lease change、无 pending step/output 和无 deadline overrun。

## 指标

以 native-A/B midpoint 或预先声明的 pooled estimator 为 baseline，按 request 和 case 报告：

- TTFT；
- TPOT，仅 `output_tokens >= 2`；
- E2EL；
- mean、p50、p95、p99；
- token count、finish reason、request order/lifecycle equivalence。

sleep 和 timewarp 的每个 case 与聚合分位绝对相对误差都必须 `<=5%`。只通过平均值不算通过。timewarp 还必须证明 causal delay 只来自 modeled kernel frontier，没有 native wall timing、deadline、step wall、residual scale、人工补时或 zero-duration shortcut。

## Uneven workload 结论规则

- simulator 完成且指标通过：该 dataset/topology 进入 acceptance domain。
- native 成功但 coverage preflight 或 simulator fail closed：不能计算模拟精度，结论是当前模型不支持，并列出补采矩阵。
- simulator 请求失败、partial completion 或 lease 污染：无效证据，不能当作精度失败或通过。

结果、误差表和 artifact 路径存放在 repository 外；skill 只保留 workload contract 和执行工具。
