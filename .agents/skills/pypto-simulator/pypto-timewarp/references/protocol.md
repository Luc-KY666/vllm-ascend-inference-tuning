# Timewarp 协议与正确性

## 时钟

共享时钟为：

```text
virtual_now = CLOCK_MONOTONIC + non_decreasing_global_offset
```

mmap保存 seqlock-protected `{sequence, offset_ns}`。TimeKeeper是唯一 writer；metric reader只读取。offset只能单调增加，不能修改全局 Python clock或timeout语义。

## Program Frontier

`build_timewarp_plan.py` 从 strict sleep plan读取：

- task/predecessor 和跨 rank control edge；
- program/callable identity；
- kernel-shape scalar duration；
- AIC/AIV/MIX resource shape和 logical block count；
- preserved synchronization/control primitive。

每个 logical block复用同一 shape cell scalar duration。deterministic list scheduler按 dependency-ready和resource availability计算 task/program frontier。不存在 block-indexed duration vector、rank-specific duration或native graph wall校准。

通信 data kernel参与 frontier；wait/notify/credit等 primitive只提供真实因果边，不把动态等待拟合成 duration。opaque collective拒绝构建。

## Runtime Step

step key是 `{dp_rank}:{step_id}`；每个 replica 独立登记，跨 replica/rank interaction通过 plan中的明确 collective/control edge表示。

1. worker在 request step开始时 `begin_step`。
2. 每个真实 distributed program提交 `{step, program, feature_family}`。
3. TimeKeeper查找预编译 causal graph frontier；unknown program/feature拒绝。
4. 原生 a2a3 orchestration和 replacement child实际执行并保留dependency/synchronization。
5. program completion后提交 graph completion；不能用其wall time替代modeled frontier。
6. worker发布 `StepResult` 前 `seal_step`。
7. engine等待该 step所有 required graph/control completion后推进virtual offset。
8. 每个 non-terminal output登记 `output_expected`，交付后 `output_delivered`。
9. observer gate清除前，后续step不能把调用方看到的token timestamp推进到未来。
10. terminal/release/error step按真实lifecycle seal，结束时pending graph/step/output必须为零。

pipelined step允许提前提交，但offset始终单调，输出只能在其 causal predecessor完成后可见。

## Startup 与 Memory

weight/KV/H2D/materialization不是 kernel duration。若有独立 operation model，按实际 lifecycle推进对应frontier；没有模型则保留真实执行或 fail closed。不得用 backend已消耗 wall time、startup deadline或残差补齐目标时长。

## Deadline/Wall Telemetry

runtime可记录 wall elapsed、deadline overrun和host overhead用于诊断；它们不能驱动virtual time。strict validation中任何 deadline overrun、unknown graph、pending state或zero-duration modeled work都使证据无效。

## 隔离

Timewarp有独立 plan mode、installer、launcher、clock文件和TimeKeeper。它不修改 sleep plan/launcher，也不 monkeypatch Python全局 `time.monotonic`、`time.perf_counter`或timeout。

## Fatal 条件

socket/clock缺失、重复 begin/seal、unknown step/program/feature、sealed后追加graph、非法/zero modeled duration、缺 predecessor、cycle、resource/collective mapping缺失、unmodeled child、control ABI冲突、空 telemetry、pending state和deadline overrun均 fatal。RPC错误不能退化到wall sleep或独立进程时钟。
