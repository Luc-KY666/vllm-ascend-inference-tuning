# 几十 k 长上下文扩展

## 可扩展性结论

现有 kernel duration 采集机制可以扩展到几十 k token，但不能通过直接 profile 一个完整几十 k request 来完成，也不能从短上下文外推。正确方案是 chunked prefill + kernel-shape 去重 + KV/page/position 分层采样。

## 为什么不能直接外推

长上下文可能引入：

- 新 prefill chunk/tail shape；
- attention tile、page-table 和 mask 边界；
- decode KV position 或 block-table shape；
- 更大的 TP/EP communication message；
- KV allocation、page growth、eviction 和 materialization；
- scheduler chunk interleave、mixed prefill/decode 和 admission 变化；
- 单次 capture 过大、DFX artifact 爆炸和 thermal drift。

即使 kernel name 不变，只要 ordered input shapes 变化就是新 cell。

## 分层矩阵

### Prefill

启用 production 相同的 chunked prefill policy。对每个 chunk size 测：

- 最小 chunk；
- tile/page 边界两侧；
- nominal full chunk；
- 多个 tail size；
- chunk index 导致 position/page-table shape 变化的点。

完整长度只用于 control-flow 和 E2E 组合验证；kernel duration 采集按唯一 shape cell 去重。

若选择 interpolation holdout，必须在运行前冻结 `anchor-low / holdout / anchor-high` 分区。只有同 kernel 的 ordered input shapes 在所有变化维度上严格共线时，才允许用两个 anchor 预测中间 holdout；holdout 不能回流到 fit。非共线 shape、离散 page/layout 切换、任意外推或多义 bracket 均 fail closed。

### Decode

按 KV page count/position 分桶，而不是逐 token profile：

- page boundary 前后；
- 短、中、长 position anchor；
- 目标最大上下文；
- active batch 退出边界。

若 page table 使用固定 capacity shape且 kernel 输入 shape 不变，可以复用 exact cell，但必须用 structure holdout 证明；不能仅凭代码推断。

### Memory

独立采集：

- KV bytes/page 与 allocation domains；
- page growth/materialization duration；
- prefix/cache/COW/eviction lifecycle；
- runtime non-KV baseline、communication window 和 scratch；
- 最大 context 下的 admission margin。

kernel scalar model 不覆盖 H2D、KV materialization 或 allocator wall time；这些需要独立 operation model 和 lifecycle event。

### Traffic

至少构造：

- long-only serial；
- short+long ragged batch；
- long prefill 与短 decode 混合；
- 多长请求 wave；
- 长 decode exit churn；
- 达到 memory pressure 但不 OOM 的 admission case。

## Artifact 和运行策略

- discovery 使用轻量 capture；只对新增 signature 做 level-4 timing。
- CPU scheduler replay 只能预测 slot/shape matrix，必须标记 diagnostic-only；它不能替代 native control capture、duration、lease 或 acceptance evidence。
- 每个 profile process 限定一个 target ordinal/shape，及时压缩或删除 build 中间物。
- 在生成前估算 artifact 大小并检查磁盘；空间不足时 fail closed。
- 控制 temperature/clock，长运行拆成短 episode 并在 train/holdout 间交错 native reference。
- 不把不同 physical topology 或 thermal episode 混成一个 formal bracket。

## Timewarp 加速比

长请求除精度外必须记录 simulator efficiency，但 wall time 只能作为运行后证据，不能进入 duration model 或 virtual clock。使用
`pypto-emulate/scripts/analyze_timewarp_acceleration.py` 从同一请求 identity 的 native/timewarp workload 和 timewarp trace 输出：

- workload-only acceleration：native measured wave makespan / timewarp measured wave wall；
- cold-total acceleration：native 含启动总 wall / timewarp 含启动总 wall；
- replay factor：measurement boundary 内 virtual horizon / trace wall horizon。

必须分开报告 cold 和 steady-state。deadline overrun、lease contamination、请求 identity 或 concurrency 不一致时，只能标记 diagnostic-only。B>1 时以整个 wave makespan 为分母，不能把单请求 E2EL 与进程总 wall 混算。

## 通过条件

长上下文 support domain 必须同时有：

1. 所有可达 kernel-shape baseline 和独立 holdout；
2. chunk/KV/page/control family coverage；
3. memory/admission/materialization evidence；
4. long-context ragged traffic 的 sleep/timewarp 5% 验收；
5. timewarp workload-only、cold-total 和 virtual-horizon replay 加速比均有独立报告；
6. 无 extrapolation、OOM、lease contamination、deadline overrun 或 thermal instability。
