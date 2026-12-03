from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .config import AnalysisConfig, resolve_path
from .metrics import evaluate_model, to_comparison_dataframe, top_mismatches


def _load_prediction_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Prediction CSV not found: {csv_path}")
    return pd.read_csv(csv_path)


def _model_name_from_prediction_filename(path: Path) -> str:
    name = path.name
    m = re.match(r"^ddc_predictions_model-(.+?)_variant-(.+?)_\d{8}_\d{6}\.csv$", name)
    if m:
        model = m.group(1)
        variant = m.group(2)
        return f"{model}_{variant}"
    return path.stem


def _resolve_input_files(config: AnalysisConfig, project_root: Path) -> list[tuple[Path, str]]:
    resolved: list[tuple[Path, str]] = []

    for item in config.input_files:
        resolved.append((resolve_path(project_root, item.path), item.model))

    if config.auto_discover_enabled:
        discover_dir = resolve_path(project_root, config.auto_discover_dir)
        globber = discover_dir.rglob if config.auto_discover_recursive else discover_dir.glob
        discovered_paths = [p for p in globber(config.auto_discover_pattern) if p.is_file()]

        sort_mode = (config.auto_discover_sort or "name").strip().lower()
        if sort_mode in {"mtime", "modified", "time"}:
            discovered_paths.sort(key=lambda p: p.stat().st_mtime)
        else:
            discovered_paths.sort(key=lambda p: p.name)

        for path in discovered_paths:
            model_name = (
                _model_name_from_prediction_filename(path)
                if config.auto_discover_model_from_filename
                else path.stem
            )
            resolved.append((path, model_name))

    # Keep first occurrence by absolute path to avoid duplicates when both manual and auto include same file.
    dedup: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for path, model in resolved:
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        dedup.append((path, model))

    return dedup


def run_analysis(config: AnalysisConfig, project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    mismatch_rows = []

    input_files = _resolve_input_files(config=config, project_root=project_root)
    if not input_files:
        raise ValueError(
            "No input prediction files found. Check input.files or input.auto_discover settings."
        )

    for path, model_name in input_files:
        df = _load_prediction_csv(path)

        needed = {config.true_label_col, config.pred_label_col}
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in {path}: {missing}")

        if config.drop_empty_prediction:
            pred = df[config.pred_label_col].fillna("").astype(str).str.strip()
            df = df[pred != ""].copy()

        result = evaluate_model(
            df=df,
            model_name=model_name,
            true_col=config.true_label_col,
            pred_col=config.pred_label_col,
            raw_col=config.raw_output_col,
            normalize_case=config.normalize_case,
            coarse_enabled=config.coarse_enabled,
            coarse_map=config.coarse_map,
        )
        metric_rows.append(result)

        mismatch_df = top_mismatches(
            df=df,
            true_col=config.true_label_col,
            pred_col=config.pred_label_col,
            normalize_case=config.normalize_case,
            top_k=config.top_mismatch_k,
        )
        if not mismatch_df.empty:
            mismatch_df.insert(0, "model", model_name)
            mismatch_rows.append(mismatch_df)

    comparison_df = to_comparison_dataframe(metric_rows)
    top_mismatch_df = (
        pd.concat(mismatch_rows, ignore_index=True)
        if mismatch_rows
        else pd.DataFrame(columns=["model", "true_label", "pred_label", "count"])
    )
    return comparison_df, top_mismatch_df


def save_reports(
    comparison_df: pd.DataFrame,
    mismatch_df: pd.DataFrame,
    config: AnalysisConfig,
    project_root: Path,
) -> tuple[Path, Path]:
    report_dir = resolve_path(project_root, config.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = report_dir / config.comparison_file
    mismatch_path = report_dir / config.mismatch_file

    comparison_df.to_csv(comparison_path, index=False, encoding="utf-8-sig")
    mismatch_df.to_csv(mismatch_path, index=False, encoding="utf-8-sig")

    return comparison_path, mismatch_path
