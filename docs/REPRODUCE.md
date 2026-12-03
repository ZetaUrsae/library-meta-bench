# 复现指南

## 环境

- Python >= 3.10
- 依赖见 `pyproject.toml`

```bash
python -m pip install -e .
```

## 数据与配置

仓库不分发原始大数据。请先按 [DATA.md](DATA.md) 准备数据，再使用相对路径配置。所有配置由程序按项目根目录解析。

主要配置：

- `configs/default.yaml`：分析任务
- `configs/predict_ddc.yaml`：DDC 预测
- `configs/api_platforms.yaml`：API 平台预设
- `configs/train_ml_baselines_profiles.yaml`：ML 基线

## 运行分析

```bash
python scripts/workflows/run_analysis.py --config configs/default.yaml
```

## 运行 DDC 预测

预测需要相应平台的 API 密钥。密钥只从环境变量读取，例如：

```bash
export DASHSCOPE_API_KEY=...
export TOKENHUB_API_KEY=...
python scripts/workflows/run_predict_ddc.py --config configs/predict_ddc.yaml
```

Windows PowerShell 请使用 `$env:DASHSCOPE_API_KEY="..."`。不要把密钥写入配置文件或提交到仓库。

### 多 Key 池（可选）

WHU MaaS 支持从本地 JSON key 池轮换多个密钥。该文件的路径不写入仓库配置，而是通过环境变量提供：

```bash
export WHU_API_KEY_POOL_FILE="path/to/whu_maas_keys.json"
```

key 池文件格式：

```json
{
  "default": "key1",
  "keys": [
    {"alias": "key1", "api_key": "..."},
    {"alias": "key2", "api_key": "..."}
  ]
}
```

未设置 `WHU_API_KEY_POOL_FILE` 时，WHU 平台会回退到单个 `WHU_API_KEY`；两者都没有时会给出明确错误。日志只记录 alias，不记录 key 值。

## 训练 ML 基线

```bash
python scripts/workflows/run_train_ml_baselines.py --config configs/train_ml_baselines_profiles.yaml --profile fine_2digit
```

当前正式基线使用 3 位 DDC 目标；配置示例中 `fine_2digit` 仅用于演示 profile 机制。

## 结果分析

```bash
python scripts/model_analysis/analyze_ddc_by_bucket.py
```

该脚本从本地预测 CSV 重新计算分桶准确率与字段增益，输出打印到标准输出。

### 早期批次（可选）

`qwen3.5-flash` 的 2026-04-25 / 04-27 预测文件已归档在仓库外。若要在分桶分析中包含该模型，设置两个环境变量：

```bash
export CORNELL_LEGACY_QWEN35_T="path/to/ddc_predictions_model-qwen3.5-flash-2026-02-23_variant-t_20260425_134554.csv"
export CORNELL_LEGACY_QWEN35_TS="path/to/ddc_predictions_model-qwen3.5-flash_variant-t-s_20260427_114807.csv"
```

未设置时脚本会跳过该模型并提示；其余模型照常计算，输出中的模型数会相应变化。已提供的报告文件不受影响。

## 指标复核

指标定义与归一化规则见 [METHODS.md](METHODS.md)。复核时请确保使用同一 1,000 本基准样本，并区分 3 位 DDC 精确匹配与完整 DDC 一致率。
