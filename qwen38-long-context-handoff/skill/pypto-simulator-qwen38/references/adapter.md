# Qwen3.8-27B Standalone Adapter

## Identity

adapter在运行时收集 checkpoint revision/digest、serving source、PyPTO、Simpler、PTOAS、CANN、Python dependencies、generated source和 topology。任何变化产生新的 evidence domain。identity写入 profile、memory、plan和bundle，并在 allocation/launch前校验。

## Standalone Hooks

profile bridge patch JIT compile和 `DistributedWorker.run/submit`，为每个 logical rank绑定 semantic program、capture role和 dispatch ordinal。两个 rank的 `target`/auxiliary program属于一个 distributed DAG，不能导出为互不相关的程序。

sleep bridge从 stacked arguments提取 runtime feature，选择 control family和 callable model，安装 rank-local child replacement，并提供合法 packed control record。

timewarp bridge在 `run_batch` 开始前登记 step，记录每个 distributed program graph，device completion后 seal，在 scheduler写 token timestamp前推进 causal frontier。

## Programs

适配器应从 runner注册表发现 `target`、`draft`、`zero`、`restore`、`copy_pages`、`resident_gather`、`resident_tail_update`、`prefix_restore` 等程序。program存在性受 MTP/prefix/cache配置影响；disabled branch需要 reachability proof。

## Feature Projection

标准 control feature包括：

- program和 prefill/decode/mixed phase；
- TP world size和 logical rank placement；
- MTP、sampling、prefix-cache categorical mode；
- request bucket；
- effective batch、actual/allocated packed rows；
- per-request query token distribution；
- KV position/page table；
- decision rows；
- collective message tensor shape。

homogeneous dense-zero-based slot signature可投影为紧凑 B/Q/P feature；permutation、hole或ragged signature必须使用对应 mixed family，不能强行投影到 homogeneous cell。

## Control ABI

从 generated host consumer确认 decision record的 dtype、rank shard、field order、status和padding。timing-only provider必须：

- 生成 vocabulary shard内的合法 token；
- 保持 active/inactive row状态；
- 填充 ABI要求的 score/status/padding；
- 对 MTP额外提供 teacher/resident/speculative state；
- 记录 provider digest和适用 feature family。

control output可按 rank变化，duration不能。

## TP Collective

adapter审计 distributed-window partial sum的 source和 generated children，将 data与control拆分：

- remote store/publish和 remote load/reduce是 data work；
- signal、ready/wait、release、reuse、credit、finish是 control primitive；
- window/task/dependency/rank rendezvous全保留在真实 a2a3。

classification写入 manifest并与 generated source hash绑定。无法拆分时标记 opaque并拒绝 strict plan。

## Memory

memory hook分类 `_allocate`、free/re-key、window和prefix mirror操作：

- TP-sharded/replicated weights；
- convolution/recurrent/KV/snapshot state；
- target/draft scratch；
- resident previous/tail；
- communication windows/signals；
- prefix mirrors/COW；
- runtime rings、staging和margin。

virtual allocation保留 exact logical extent、VA、rank和free顺序。native logical capacity与simulator physical committed memory使用独立 ledger，避免重复计数。

## Matrix Builder

shape suite生成器输入 topology、scheduler limits、chunk/page policy和 enabled lifecycle。输出 train/holdout split、control families、kernel boundary cells、memory points和traffic cases。Q/P/B不改变 operator identity；对于 `qwen_paged_attention_aic/aiv`，adapter从 ordered slot signature投影 exact `(token_count, position)` latency context，使同一算子按实际历史KV工作量选择实测 duration。

ragged/mixed case至少包含不同 query length、不同 output length、exit churn和长短请求共存。长上下文按 chunk/page/position分层，每个 admitted position context都需要独立 train和holdout，不能从短 cell外推。

## Strict Checks

- 双 rank topology和physical lease稳定；
- expected programs/callables与 source hash一致；
- every reachable child modeled或 preserved；
- control ABI provider适配当前 feature；
- communication classification完整；
- memory identity/bytes/lifecycle完整；
- unknown feature、ragged projection、MTP/cache branch或shape miss立即拒绝。

实验路径、采集数、误差和 acceptance 状态不写入本 reference。
