# 延迟模型验证

## 数据划分

在采集或拟合前固定：

- train：用于构建 kernel-shape distribution；
- cell holdout：已见 signature 的新独立 workload；
- shape holdout：矩阵内部、未用于拟合的 shape；
- structure holdout：新请求组合但可达 signature 全部已测；
- E2E traffic set：只用于最终 simulator 验收。

同一 dispatch、同一 thermal episode 或同一重复 layer 不能跨 train/holdout 冒充独立证据。

## 必须报告的指标

对每个 holdout observation `i`：

```text
absolute_error_i = abs(pred_i - native_i) / native_i
signed_error_i   = (pred_i - native_i) / native_i
```

同时报告：

- per-cell median/p95/max absolute error；
- duration-weighted absolute error；
- duration-weighted signed error；
- control-flow DAG modeled critical-path error；
- coverage rate 和缺失 signature count；
- 按 kernel、phase、resource、collective/data 分类的误差；
- 按 workload/environment 分组的稳定性。

总体均值不能掩盖高权重 kernel、critical path 或某个 workload 的失败。

## 可靠性门禁

strict model 至少要求：

1. lookup identity 精确为 `(kernel_name, ordered_input_shapes)`；
2. 每个 baseline cell 达到独立 workload 最小数；
3. 无 rank/caller/program/task/site 参与 duration 选择；
4. shape conflict、control sample、zero duration 和非法单位已拒绝；
5. 未见 shape 默认拒绝，只有完整矩阵域内才允许声明插值；
6. estimator 在预先声明的规则内选择；
7. holdout 的 weighted error 与 critical-path error 达到项目阈值；
8. 环境 identity、温度和 clock 风险被记录。

单个 kernel-name 使用 mean/median/rms/p90/p95 override 时，规则只能匹配 exact kernel name，并在读取 holdout 之前由 train distribution 或 kernel 语义确定。不能按 Q/P/B、rank、caller 或 site 调 estimator。

## E2E 不反向校准

以下信号只能验证，不得进入 duration prediction：

- native request wall time；
- graph wall/deadline；
- scheduler step wall；
- TTFT/TPOT/E2EL residual；
- 手工 scale/bias 或按 workload 补时。

若 kernel holdout 通过但 E2E 失败，应定位 control coverage、resource overlap、communication、memory lifecycle、scheduler 或 traffic mismatch，再补证据；不得直接调整 duration 使某个请求命中。

## 输出

`model-validation.json` 至少包含 data split digest、model digest、环境 identity、coverage、上述 metrics、per-family status 和最终 `strict_ready`。结果文件是本机证据，不放入 skill；skill 只保留生成和校验它的实现路径。
