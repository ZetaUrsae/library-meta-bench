from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_metrics_module():
    module_path = SRC / "llm_book_classify_verify" / "metrics.py"
    spec = importlib.util.spec_from_file_location("metrics_local", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load metrics module for tests.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluate_model_basic() -> None:
    metrics = _load_metrics_module()

    df = pd.DataFrame(
        {
            "true_label": ["A1", "B2", "C3", "A1"],
            "pred_label": ["A1", "B2", "X9", ""],
            "raw_model_output": ["{}", "{}", "{}", "ERROR: timeout"],
        }
    )

    result = metrics.evaluate_model(
        df=df,
        model_name="demo",
        true_col="true_label",
        pred_col="pred_label",
        raw_col="raw_model_output",
        normalize_case=True,
        coarse_enabled=True,
        coarse_map={"A": "S", "B": "S", "C": "S", "X": "N"},
    )

    assert result.samples == 4
    assert 0.0 <= result.weighted_f1 <= 1.0
    assert result.non_empty_rate == 0.75
    assert result.api_error_rate == 0.25


def test_top_mismatches_returns_rows() -> None:
    metrics = _load_metrics_module()

    df = pd.DataFrame(
        {
            "true_label": ["A1", "A1", "B2", "B2"],
            "pred_label": ["A2", "A2", "B2", "C3"],
        }
    )
    out = metrics.top_mismatches(
        df=df,
        true_col="true_label",
        pred_col="pred_label",
        normalize_case=True,
        top_k=10,
    )

    assert not out.empty
    assert {"true_label", "pred_label", "count"}.issubset(out.columns)
