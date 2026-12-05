---
name: pypto-latency-model
summary: 将独立 hardware observations 拟合为严格 scalar kernel-shape lookup，并用预先隔离的 holdout 验证 coverage、误差和稳定性。
---

# PyPTO Latency Model

本 skill 实现主流程阶段 3。模型只预测 outlined child 内每个 logical kernel block 的 duration；不拟合 request、graph 或 scheduler wall time。

## Identity

operator lookup key固定为：

```text
(kernel_name, ordered_input_shapes)
```

普通 kernel的该 key直接映射 scalar duration distribution。对于经 adapter显式注册、且内核循环边界确实依赖输入值的 kernel，同一 operator group可包含多个 exact `latency_context` duration point。context只选择同一算子的实测 point，不改变 operator identity。

`ordered_input_shapes` 仅包含按 argument index 排序的 INPUT/INOUT shape。output shape、block num/index、rank、caller、program、task/site和调用位置不得进入 identity或context。Q/P/B请求标签也不得直接进入；adapter必须从 exact runtime tensor/control values投影最小 logical-work context，并证明投影无损。

## Fit

```bash
python scripts/fit_kernel_latency_models.py \
  --manifest train-kernel-profile.json \
  --output /path/to/model \
  --min-samples 3 --min-workloads 3
```

流程：

1. schema 和单位校验；
2. 排除 synchronization/control dynamic wait；
3. 按 shape-only operator signature分组；
4. adapter注册的 value-dependent kernel再按 exact latency context分 point；
5. 按 workload_id 统计每个 point的独立 workload；
6. 保存 raw distribution、mean/median/rms/p90/p95/min/max；
7. 依据最小 sample/workload 数标记 confidence；
8. 写 coverage、provenance、environment identity 和 manifest digest。

exact kernel-name estimator override 允许：

```bash
--kernel-duration-estimator KERNEL_NAME=p95
```

override 只能 exact-name 匹配，并且必须在读取 holdout/E2E 之前由 train distribution 或 kernel 语义声明。最终 key不变。

## Holdout

train/cell-holdout/shape-holdout/structure-holdout/E2E 必须在 fit 前划分。执行：

```bash
python scripts/validate_kernel_profile_model.py \
  --model /path/to/kernel_model_manifest.json \
  --profile holdout-kernel-profile.json \
  --output /path/to/model-validation.json
```

必须报告 per-cell absolute/signed error、duration-weighted absolute/signed error、critical-path error、coverage miss、按 kernel/phase/resource/collective 分类误差和 environment/thermal stability。完整判定见 `../references/latency-model-validation.md`。

## 插值

默认 exact-only。shape interpolation仅适用于没有 `duration_conditioning`、且 adapter没有为查询返回 latency context的普通 kernel。adapter返回非空 context时，legacy unconditioned group、缺失 exact shape、缺失 exact context point以及所有 shape/context插值都必须 fail closed。`--enable-collinear-shape-interpolation` 只声明以下受限能力：同一个 exact kernel name、相同 ordered-input shape schema、两个 measured anchor之间，查询 shape的所有变化维度必须共享同一个线性 fraction。resolver只对 scalar duration做线性组合，operator identity仍是完整 `(kernel_name, ordered_input_shapes)`。

```bash
python scripts/fit_kernel_latency_models.py \
  --manifest anchor-low.json \
  --manifest anchor-high.json \
  --output /path/to/model \
  --min-samples 3 --min-workloads 3 \
  --enable-collinear-shape-interpolation
```

只有 profile matrix 在两端完整、独立 shape holdout 位于两端之间、且 holdout 证明误差门禁后，才能将该 bracket 用于 strict plan。多义 bracket、shape schema变化、非共线维度、缺失 estimator 和任何外推都 fail closed。holdout profile 不得加入 fit inputs。

对于几十 k 长上下文，优先按 chunk/page/position 采 exact shape；插值只能减少中间 chunk shape 的 baseline 数，不能替代 chunk control、KV/page、memory 或 E2E evidence。

## E2E 隔离

native graph wall、step wall、TTFT、TPOT、E2EL、deadline 或 residual 只能作为验证证据，不能用于 estimator、scale、bias、补时或 timewarp duration。

## 输出门禁

`strict_ready=true` 至少要求：

- 所有 admitted reachable data/compute kernel shape 有模型；
- baseline workload count 达标；
- 无 identity leak、signature conflict、control sample 或非法外推；
- 独立 holdout 和 critical path 达到项目阈值；
- model/env/profile digest 完整。

fixture 只验证实现，不是性能证据。具体模型结果存放在 repository 外。
