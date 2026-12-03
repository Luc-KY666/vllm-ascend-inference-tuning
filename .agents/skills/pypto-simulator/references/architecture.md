# PyPTO Simulator 架构

## 分层

```text
request dataset
  -> serving/scheduler/request lifecycle
  -> PyPTO orchestration + a2a3 dependency/synchronization
  -> outlined child control manifest
  -> kernel-shape scalar latency lookup
  -> sleep device delay / timewarp causal frontier
```

simulation 复用上三层，只替换最后一层有证据的 data/compute work。目标是 timing 和 lifecycle，不是模型数值输出。

## 四种 evidence

1. **control**：program、task、predecessor、callable、resource、control-output 和 collective protocol，无性能时长。
2. **kernel**：`(kernel_name, ordered_input_shapes) -> scalar duration distribution`。
3. **memory**：allocation domain、logical extent、materialization、admission 和 lifecycle operation。
4. **traffic**：independent requests、arrival、completion 和 native/simulator metrics。

四者不能互相替代。尤其不能把 request/graph wall time拟合成 kernel duration。

## 必须保留的语义

- orchestration、scope、TensorMap RAW/WAW 和显式 dependency；
- TaskId completion、fanin/fanout、early dispatch 和 sync boundary；
- AIC/AIV/MIX resource shape；
- distributed window、signal、epoch、credit、ACK/FIN；
- serving allocation、dispatch、reclaim 和 request state；
- control-output ABI、terminal/non-terminal lifecycle；
- TP/DP/EP rank placement 和 collective ordering。

## 性能替换

可替换：

- 有 exact kernel-shape evidence 的 compute child；
- 能拆分并独立测量的 communication data child；
- 对应的合法 timing-only control-output provider。

必须 preserve：

- wait/notify/ready/release/credit/barrier 等动态同步 primitive；
- scheduler、allocator、request lifecycle；
- 未声明为 simulator operation model 的 host/H2D/materialization 工作。

无法拆分 data work 与 dynamic wait 的 opaque collective必须 fail closed。

## Sleep

sleep 基于真实 a2a3，在同一 child boundary执行 device replacement delay。它保留 runtime 调度和同步；virtual memory interposer保留 logical weight/KV extent、free顺序和 admission，同时避免为允许虚拟化的 domain提交 physical HBM。

## Timewarp

timewarp 使用同一 strict plan，把 kernel scalar durations按 task dependency和 resource contention组成 causal frontier，再映射到 step/token output。虚拟时钟只由 modeled frontier推进；native wall、deadline、step timing和 E2E residual只能作为验证证据。

## Adapter 边界

通用实现只消费 schema 和 hooks。模型 adapter负责：

- serving/checkpoint/runtime identity；
- program/phase/lifecycle 和 feature extractor；
- task/kernel 到 tensor role；
- control-output ABI；
- memory allocation/materialization；
- collective data/control 分类；
- request/tokenizer/metric bridge。

模型实现放独立 skill。通用 planner、hook、launcher不得按模型名分支。

## Strict coverage

每个 compiled child必须是 modeled、preserved control或有 source-hash-bound unreachable proof。每个 admitted request还必须命中 control family、kernel-shape、memory point和topology/collective contract。任何 miss、identity漂移或非法外推都在启动前拒绝。
