from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class InputFile:
    path: Path
    model: str


@dataclass
class AnalysisConfig:
    input_mode: str
    input_files: list[InputFile]
    auto_discover_enabled: bool
    auto_discover_dir: Path
    auto_discover_pattern: str
    auto_discover_recursive: bool
    auto_discover_sort: str
    auto_discover_model_from_filename: bool
    true_label_col: str
    pred_label_col: str
    raw_output_col: str
    normalize_case: bool
    drop_empty_prediction: bool
    top_mismatch_k: int
    coarse_enabled: bool
    coarse_source: str
    coarse_map: dict[str, str]
    report_dir: Path
    comparison_file: str
    mismatch_file: str


def load_config(config_path: Path) -> AnalysisConfig:
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Config must be a mapping.")

    input_cfg = data.get("input", {})
    auto_discover_cfg = input_cfg.get("auto_discover", {})
    col_cfg = data.get("columns", {})
    analysis_cfg = data.get("analysis", {})
    coarse_cfg = data.get("coarse_mapping", {})
    output_cfg = data.get("output", {})

    files: list[InputFile] = []
    for item in input_cfg.get("files", []):
        files.append(
            InputFile(
                path=Path(item["path"]),
                model=str(item["model"]),
            )
        )

    auto_dir = Path(str(auto_discover_cfg.get("dir", "data/aliyun_bailian_20260618")))

    return AnalysisConfig(
        input_mode=str(input_cfg.get("mode", "multi")),
        input_files=files,
        auto_discover_enabled=bool(auto_discover_cfg.get("enabled", False)),
        auto_discover_dir=auto_dir,
        auto_discover_pattern=str(
            auto_discover_cfg.get("pattern", "ddc_predictions_model-*_variant-*_*.csv")
        ),
        auto_discover_recursive=bool(auto_discover_cfg.get("recursive", False)),
        auto_discover_sort=str(auto_discover_cfg.get("sort", "name")),
        auto_discover_model_from_filename=bool(
            auto_discover_cfg.get("model_from_filename", True)
        ),
        true_label_col=str(col_cfg.get("true_label", "true_label")),
        pred_label_col=str(col_cfg.get("pred_label", "pred_label")),
        raw_output_col=str(col_cfg.get("raw_output", "raw_model_output")),
        normalize_case=bool(analysis_cfg.get("normalize_case", True)),
        drop_empty_prediction=bool(analysis_cfg.get("drop_empty_prediction", False)),
        top_mismatch_k=int(analysis_cfg.get("top_mismatch_k", 20)),
        coarse_enabled=bool(coarse_cfg.get("enabled", False)),
        coarse_source=str(coarse_cfg.get("source", "first_character")),
        coarse_map={str(k): str(v) for k, v in (coarse_cfg.get("map", {}) or {}).items()},
        report_dir=Path(str(output_cfg.get("report_dir", "outputs/reports"))),
        comparison_file=str(output_cfg.get("comparison_file", "model_comparison.csv")),
        mismatch_file=str(output_cfg.get("mismatch_file", "top_mismatches.csv")),
    )


def resolve_path(base_dir: Path, value: Path) -> Path:
    if value.is_absolute():
        return value
    return base_dir / value


def dump_effective_config(cfg: AnalysisConfig) -> dict[str, Any]:
    return {
        "input_mode": cfg.input_mode,
        "input_files": [{"path": str(i.path), "model": i.model} for i in cfg.input_files],
        "auto_discover_enabled": cfg.auto_discover_enabled,
        "auto_discover_dir": str(cfg.auto_discover_dir),
        "auto_discover_pattern": cfg.auto_discover_pattern,
        "auto_discover_recursive": cfg.auto_discover_recursive,
        "auto_discover_sort": cfg.auto_discover_sort,
        "auto_discover_model_from_filename": cfg.auto_discover_model_from_filename,
        "true_label_col": cfg.true_label_col,
        "pred_label_col": cfg.pred_label_col,
        "raw_output_col": cfg.raw_output_col,
        "normalize_case": cfg.normalize_case,
        "drop_empty_prediction": cfg.drop_empty_prediction,
        "top_mismatch_k": cfg.top_mismatch_k,
        "coarse_enabled": cfg.coarse_enabled,
        "coarse_source": cfg.coarse_source,
        "coarse_map_size": len(cfg.coarse_map),
        "report_dir": str(cfg.report_dir),
        "comparison_file": cfg.comparison_file,
        "mismatch_file": cfg.mismatch_file,
    }
