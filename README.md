# Cornell Library Metadata Lab

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24774545.svg)](https://doi.org/10.5281/zenodo.24774545)

[中文](#中文) · [English](#english)

## 中文

面向康奈尔大学图书馆公开书目元数据的可复现分析工作流。当前主线是 **DDC（Dewey Decimal Classification）大模型 / 机器学习基准测试**：在同一批 1,000 本英文书上，比较不同模型与输入字段组合的 3 位 DDC 分类准确率，并提供传统机器学习基线。

### 主要特性

- 同一基准样本上的 12 模型 × 4 输入变体统一对比。
- 四种输入变体：题名（T）、题名+摘要（T+A）、题名+出版者（T+P）、题名+主题词（T+S）。
- 统一 DDC 归一化与 3 位精确匹配指标，提供完整 DDC 一致性与层级指标。
- 传统 ML 基线（MultinomialNB、LogisticRegression、LinearSVC）与分桶分析。
- 可复用的 CLI 与工作流脚本；配置使用相对路径，便于迁移。

### 目录结构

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

### 快速开始

```bash
python -m pip install -e .
python scripts/workflows/run_analysis.py --config configs/default.yaml
```

预测任务需要相应平台的 API 密钥；密钥只从环境变量读取，不写入仓库。详见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。

### 数据

仓库不直接分发原始大数据和全部预测产物。数据来源、样本构建与获取方式见 [docs/DATA.md](docs/DATA.md)。

### 结果速览

- 12 个模型中，`T+S` 在全部模型上都是最佳变体。
- 最佳 3 位 DDC 精确匹配率为 `deepseek-v4-pro` 的 71.1%（T+S）。
- 传统 ML 基线中 LinearSVC 为 49.1%（T 变体），低于最强 LLM，但在个别类目上表现接近。
- 完整准确率表与分桶分析见 [docs/RESULTS.md](docs/RESULTS.md)。

### 文档

- [数据说明](docs/DATA.md)
- [方法](docs/METHODS.md)
- [结果](docs/RESULTS.md)
- [复现指南](docs/REPRODUCE.md)
- [引用](docs/CITATION.md)

### 引用与许可

- 代码：MIT，见 [LICENSE](LICENSE)。
- 文档：CC BY 4.0，见 [docs/LICENSE_DOCS.md](docs/LICENSE_DOCS.md)。
- 数据：不在仓库中分发；使用前请确认 Cornell 元数据使用条款。
- 引用方式见 [docs/CITATION.md](docs/CITATION.md)。

---

## English

Reproducible workflows for Cornell University Library public bibliographic metadata. The current main line is a **DDC (Dewey Decimal Classification) benchmark for large language models and machine-learning baselines**: on the same set of 1,000 English books, we compare 3-digit DDC classification accuracy across models and input-field variants, together with traditional ML baselines.

### Key features

- A unified comparison of 12 models × 4 input variants on the same benchmark sample.
- Four input variants: title (T), title + abstract (T+A), title + publisher (T+P), and title + subjects (T+S).
- Shared DDC normalization and 3-digit exact-match metrics, with full-DDC consistency and hierarchical metrics also available.
- Traditional ML baselines (MultinomialNB, LogisticRegression, LinearSVC) and bucket-level analysis.
- Reusable CLI and workflow scripts; configurations use relative paths for portability.

### Repository layout

```text
src/llm_book_classify_verify/   reusable package code
scripts/workflows/              standard workflow entrypoints
scripts/data_profiling/         raw MARC profiling
scripts/data_quality/           data quality checks
scripts/data_sampling/          filtering and sampling
scripts/model_analysis/         result comparison and bucket analysis
configs/                        analysis, prediction, and ML configs
docs/                           data, methods, results, reproduction, and citation docs
outputs/reports/                summary tables and analysis reports
reference/                      literature information (no third-party PDFs)
```

### Quick start

```bash
python -m pip install -e .
python scripts/workflows/run_analysis.py --config configs/default.yaml
```

Prediction tasks require API keys for the corresponding platforms. Keys are read only from environment variables and are never stored in the repository. See [docs/REPRODUCE.md](docs/REPRODUCE.md).

### Data

The repository does not redistribute the original large datasets or all prediction outputs. See [docs/DATA.md](docs/DATA.md) for data sources, sample construction, and access notes.

### Results at a glance

- `T+S` is the best variant for all 12 models.
- The best 3-digit DDC exact-match accuracy is 71.1% by `deepseek-v4-pro` (T+S).
- Among traditional ML baselines, LinearSVC reaches 49.1% (T variant), below the strongest LLM but close on a few individual classes.
- See [docs/RESULTS.md](docs/RESULTS.md) for the full accuracy table and bucket analysis.

### Documentation

- [Data](docs/DATA.md)
- [Methods](docs/METHODS.md)
- [Results](docs/RESULTS.md)
- [Reproduction guide](docs/REPRODUCE.md)
- [Citation](docs/CITATION.md)

### Citation and licensing

- Code: MIT, see [LICENSE](LICENSE).
- Documentation: CC BY 4.0, see [docs/LICENSE_DOCS.md](docs/LICENSE_DOCS.md).
- Data: not redistributed in this repository; confirm Cornell metadata reuse terms before use.
- Citation details: [docs/CITATION.md](docs/CITATION.md).
