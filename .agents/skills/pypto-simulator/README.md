# PyPTO Simulator

面向任意 `pypto-serving` 模型的 task-level simulation 实现。它保留 serving、scheduler、PyPTO orchestration、依赖、同步和 request lifecycle，只替换有可靠 kernel-shape latency evidence 的 device child。

## 四阶段流程

```text
执行面/控制流发现
  -> kernel 输入矩阵与 duration 采集
  -> latency model 独立 holdout 验证
  -> 多请求数据集的 native/sleep/timewarp 精度验收
```

1. **发现**：inspect topology、program、compiled child、tensor role、collective、control output、memory lifecycle，并采集 duration-free control DAG。
2. **矩阵**：从 kernel ordered input shapes、tile/page/bucket 边界、collective message shape 和模型动态分支反推最小采集矩阵；每个 baseline cell 至少三个独立 workload。
3. **模型验证**：fit 与 holdout 严格分离，验证 exact coverage、per-cell error、duration-weighted error、critical path、环境稳定性和 fail-closed 行为。
4. **E2E 验收**：使用独立请求数据集覆盖长度、并发、到达模式和动态 batching，在同 topology 上完成 `native-A -> sleep -> causal timewarp -> native-B`；TTFT/TPOT/E2EL 的每个 case 和聚合分位误差均不得超过 5%。

详细 agent 操作入口见 [SKILL.md](SKILL.md)。

## 目录

```text
pypto-simulator/
|-- SKILL.md                         四阶段主流程和硬合同
|-- scripts/pypto_simulator.py       schema-v2 generate/bundle/launch CLI
|-- pypto-common/                    schema、validator、adapter loader
|-- pypto-profile/                   control/kernel/memory/traffic evidence
|-- pypto-latency-model/             scalar kernel-shape fit 与 holdout
|-- pypto-emulate/                   strict plan、sleep、E2E validation
|-- pypto-timewarp/                  causal virtual clock
|-- references/                      通用实现参考
`-- examples/                        通用 workload/contract fixture
```

历史实验、具体模型数值、误差表和本机 artifact 路径不属于 skill，必须存放在 repository 外的本机 results 目录。

## 性能合同

```text
(kernel_name, ordered_input_shapes) -> scalar duration distribution
```

- `ordered_input_shapes` 仅包含按参数 index 排序的 `INPUT/INOUT` shape。
- output shape、block index、caller、program、rank、task/site、请求长度和调用位置不得进入 duration identity。
- 每个 logical block 使用同一 shape cell 的 scalar duration。
- 通信数据 kernel 与同步控制 primitive 分开：数据搬运/归约可按 shape 建模；wait/notify/credit/ACK 保留原生同步，不拟合其动态等待。

## 新模型接入

通用代码不增加模型名判断。模型 skill 只提供：

- serving/toolchain/checkpoint identity；
- program、topology placement 和 collective protocol；
- feature extractor 与 profile matrix 生成规则；
- tensor role、memory lifecycle 和 control-output ABI；
- shared-runner hook 或 standalone bridge；
- tokenizer/request/metric adapter。

抽取方法见 [references/model-specialization.md](references/model-specialization.md)。Dense、TP collective 与 MoE/EP 都使用同一通用 schema；MoE 的 routing、expert occupancy 和 all-to-all shape 是模型矩阵维度，不是新的 latency identity。

## 关键参考

- [profile-matrix-design.md](references/profile-matrix-design.md)
- [latency-model-validation.md](references/latency-model-validation.md)
- [traffic-validation.md](references/traffic-validation.md)
- [long-context.md](references/long-context.md)
- [model-specialization.md](references/model-specialization.md)
- [manifest-contract.md](references/manifest-contract.md)
- [automation.md](references/automation.md)

## 回归

```bash
python -m pytest -q \
  .agents/skills/pypto-simulator/pypto-profile/tests \
  .agents/skills/pypto-simulator/pypto-latency-model/tests \
  .agents/skills/pypto-simulator/pypto-emulate/tests \
  .agents/skills/pypto-simulator/pypto-timewarp/tests \
  .agents/skills/pypto-simulator/tests
```

fixture 只验证实现合同，不能替代硬件 profile、holdout 或 E2E acceptance。
