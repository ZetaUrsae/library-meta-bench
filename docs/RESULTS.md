# 结果

## 主准确率表

指标：3 位 DDC 精确匹配；样本：同一 1,000 本英文书。

| Model | T | T+A | T+P | T+S | Route |
|---|---:|---:|---:|---:|---|
| deepseek-v4-flash | 53.2% | 58.3% | 55.4% | 63.4% | API |
| deepseek-v4-pro | 63.1% | 68.5% | 65.2% | 71.1% | API |
| deepseek-v4.1-flash | 54.0% | 61.9% | 57.0% | 66.2% | API |
| deepseek-v4.1-flash-1017 | 54.6% | 63.3% | 57.5% | 66.1% | API |
| kimi-k3.1-pro | 58.9% | 65.0% | 60.9% | 68.5% | API |
| qwen3.5-flash | 39.6% | 46.3% | 40.9% | 46.3% | API |
| qwen3.6-flash | 42.7% | 46.4% | 42.0% | 47.7% | API |
| qwen3.6-max | 57.1% | 61.7% | 58.5% | 64.0% | API |
| qwen3.6-plus | 52.1% | 56.4% | 52.6% | 58.7% | API |
| qwen4-max | 58.9% | 64.8% | 61.3% | 68.1% | API |
| Hy4 flash | 52.7% | 52.7% | 53.7% | 62.4% | WorkBuddy |
| GLM-5.3-Flash | 57.3% | 60.4% | 57.9% | 63.9% | WorkBuddy |

## 主要观察

1. `T+S` 对全部 12 个模型都是最佳变体。
2. `T+P` 通常最弱。
3. 模型档位影响明显：同代 qwen3.6 中 `max > plus > flash` 在 4/4 变体上成立。
4. 跨代增益有限：qwen3.6-max → qwen4-max 仅提升约 1.8–4.1 个百分点。
5. 路线内部差异可比；跨路线差异同时受模型与交互方式影响。

## 机器学习基线（T 变体）

| Model | 3-digit acc | macro-F1 |
|---|---:|---:|
| MultinomialNB | 19.6% | 0.081 |
| LogisticRegression | 38.2% | 0.209 |
| LinearSVC | 49.1% | 0.322 |

ML 基线整体低于最强 LLM，但 LinearSVC 在 DDC 300–399 桶达到 52%，高于 Hy4 flash 的 40%。

## 分桶分析

- 强 API 模型跨桶波动较小：`deepseek-v4-pro` 的 T 变体跨桶范围为 57%–71%。
- 对话窗口模型波动更大：Hy4 flash 为 40%–64%，GLM-5.3-Flash 为 49%–68%。
- 300–399（社会科学）是 Hy4 flash 最弱桶。
- 900–999 桶中，12 个模型里有 8 个出现负的 T+S 增益；主题词对该类目可能不利。
- “主题词更利于抽象类目”的假设未获支持（p = 0.148，不显著）。

完整表格见 `outputs/reports/llm_ddc_accuracy_summary_by_batch.md` 和 `outputs/reports/ddc_bucket_analysis_20261202.txt`。
