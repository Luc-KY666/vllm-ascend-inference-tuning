# 自动化 Workflow

`scripts/pypto_simulator.py` 是用户入口。workflow把四阶段拆成可恢复、hash-bound、fail-closed stage；大 profile/build artifact只被引用，不复制到 bundle。

## Generate

```bash
python scripts/pypto_simulator.py generate \
  --model-spec /path/to/model-spec.json \
  --workspace /path/to/workspace
```

`model-spec.json` 只描述实现和目标 domain：adapter、source/runtime identity获取命令、topology、programs、matrix generator、profile commands、memory commands、traffic contracts和metric mapping。它不内嵌历史采集结果。

## Schema-v2 DAG

```text
inspect
  -> matrix
  -> profile
  -> export
  -> fit
  -> model-validation

inspect -> memory
profile -> reachability

model-validation + memory + reachability
  -> sleep-plan
  -> timewarp-plan

sleep-plan + timewarp-plan
  -> traffic-validation
  -> acceptance
  -> bundle
```

### Stage outputs

| Stage | Required output |
| --- | --- |
| inspect | source/runtime/checkpoint/topology/program identity |
| matrix | train/holdout cells、control families、memory/traffic points |
| profile | raw clean native dispatch inventory |
| export | duration-free control manifests + scalar kernel profiles |
| fit | kernel model manifest |
| model-validation | independent coverage/error/critical-path report |
| memory | operation/lifecycle/footprint model |
| reachability | compiled child modeled/preserved/unreachable audit |
| sleep-plan | strict simulation plan + coverage |
| timewarp-plan | causal plan + protocol validation |
| traffic-validation | independent native/sleep/timewarp per-case metrics |
| acceptance | 5% gate、lease/completion/lifecycle verdict |

每个 stage写 `stage.json`，包含 command、resolved env、input/output SHA256、dependency digests、return code和status。dependency或runtime identity变化时，所有 downstream stage失效。

## Resume

`generate` 可重复运行：已完成且 digest匹配的stage跳过；失败stage及其下游重跑。禁止通过手工编辑stage状态、复制旧 artifact或 `--force` 保留失效证据。

## Bundle

只有 `acceptance` 通过才能生成 bundle。bundle至少hash绑定 adapter/runtime identity、model validation、memory profile、reachability、sleep/timewarp plan、traffic contract/acceptance和launcher command。

```bash
python scripts/pypto_simulator.py inspect-bundle --bundle /path/to/simulation_bundle.json
python scripts/pypto_simulator.py launch --bundle /path/to/simulation_bundle.json \
  --mode sleep --output /path/to/run
```

launch默认重新验证所有 hash和support-domain feature。请求不在 domain内时在allocation/dispatch前拒绝。

## Formal Traffic

traffic-validation按 case物化 deterministic requests，并执行 adjacent bracket：

```text
native-A -> sleep -> timewarp -> native-B
```

同一 case不得跨 physical topology混合。每个 leg检查空卡预检、PID/rank、lease、exact completion、token/finish lifecycle和pending/deadline。任何 evidence污染使该 bracket无效，不得通过重用其他 leg补齐。

## Local Results

workflow workspace和结果目录位于 repository 外。skill/repository只保存 schema、runner、adapter和fixture；不保存采集产物、误差表、support status或本机绝对artifact路径。

## Prune

```bash
python scripts/pypto_simulator.py prune --root /path/to/workspace
python scripts/pypto_simulator.py prune --root /path/to/workspace \
  --apply --report /path/to/prune.json
```

prune只删除未被 bundle/stage manifest引用的 build中间物。执行前检查磁盘和引用图，不删除用户或外部进程的artifact。
