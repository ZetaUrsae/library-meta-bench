# Cornell Library Metadata Lab

面向康奈尔大学图书馆公开书目元数据的可复现分析工作流。当前主线是 **DDC（Dewey Decimal Classification）大模型 / 机器学习基准测试**：在同一批 1,000 本英文书上，比较不同模型与输入字段组合的 3 位 DDC 分类准确率，并提供传统机器学习基线。

## 主要特性

- 同一基准样本上的 12 模型 × 4 输入变体统一对比。
- 四种输入变体：题名（T）、题名+摘要（T+A）、题名+出版者（T+P）、题名+主题词（T+S）。
- 统一 DDC 归一化与 3 位精确匹配指标，提供完整 DDC 一致性与层级指标。
- 传统 ML 基线（MultinomialNB、LogisticRegression、LinearSVC）与分桶分析。
- 可复用的 CLI 与工作流脚本；配置使用相对路径，便于迁移。

## 目录结构

```text
src/llm_book_classify_verify/   可复用包代码
scripts/workflows/              标准工作流入口
scripts/data_profiling/         原始 MARC 剖析
scripts/data_quality/           数据质量检查
scripts/data_sampling/          过滤与抽样
scripts/model_analysis/         结果比较与分桶分析
configs/                        分析、预测、ML 基线配置
docs/                           数据、方法、结果、复现与引用说明
outputs/reports/                汇总表与分析报告
reference/                      文献信息（不分发第三方 PDF）
```

## 快速开始

```bash
python -m pip install -e .
python scripts/workflows/run_analysis.py --config configs/default.yaml
```

预测任务需要相应平台的 API 密钥；密钥只从环境变量读取，不写入仓库。详见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。

## 数据

仓库不直接分发原始大数据和全部预测产物。数据来源、样本构建与获取方式见 [docs/DATA.md](docs/DATA.md)。

## 结果速览

- 12 个模型中，`T+S` 在全部模型上都是最佳变体。
- 最佳 3 位 DDC 精确匹配率为 `deepseek-v4-pro` 的 71.1%（T+S）。
- 传统 ML 基线中 LinearSVC 为 49.1%（T 变体），低于最强 LLM，但在个别类目上表现接近。
- 完整准确率表与分桶分析见 [docs/RESULTS.md](docs/RESULTS.md)。

## 文档

- [数据说明](docs/DATA.md)
- [方法](docs/METHODS.md)
- [结果](docs/RESULTS.md)
- [复现指南](docs/REPRODUCE.md)
- [引用](docs/CITATION.md)

## 引用与许可

- 代码：MIT，见 [LICENSE](LICENSE)。
- 文档：CC BY 4.0，见 [docs/LICENSE_DOCS.md](docs/LICENSE_DOCS.md)。
- 数据：不在仓库中分发；使用前请确认 Cornell 元数据使用条款。
- 引用方式见 [docs/CITATION.md](docs/CITATION.md)。
