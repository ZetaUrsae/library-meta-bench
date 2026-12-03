from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import f1_score


@dataclass
class MetricResult:
    model: str
    samples: int
    non_empty_rate: float
    exact_match_rate: float
    acc_full_norm: float
    acc_3digit: float
    acc_2digit: float
    acc_1digit: float
    macro_f1: float
    weighted_f1: float
    coarse_match_rate: float
    api_error_rate: float


def _normalize(series: pd.Series, normalize_case: bool) -> pd.Series:
    s = series.fillna("").astype(str).str.strip()
    return s.str.upper() if normalize_case else s


def _safe_f1(y_true: list[str], y_pred: list[str], average: str) -> float:
    if not y_true:
        return 0.0
    try:
        return float(f1_score(y_true, y_pred, average=average, zero_division=0))
    except Exception:
        return 0.0


def _ddc_int_value(label: str) -> int | None:
    token = _extract_ddc_token(label)
    if not token:
        return None

    try:
        return int(float(token))
    except ValueError:
        return None


def _extract_ddc_token(label: str) -> str:
    if not label:
        return ""

    text = str(label).strip()
    if not text or text.lower() == "nan":
        return ""

    match = re.search(r"\d[\d./]*", text)
    if not match:
        return ""

    token = match.group(0).replace("/", "")
    if token.count(".") > 1:
        first = token.find(".")
        token = token[: first + 1] + token[first + 1 :].replace(".", "")
    token = token.strip(".")
    return token


def _ddc_level_label(label: str, level: int) -> str:
    value = _ddc_int_value(label)
    if value is None:
        return ""

    if level == 3:
        return f"{value:03d}"
    if level == 2:
        return f"{(value // 10) * 10:03d}"
    if level == 1:
        return f"{(value // 100) * 100:03d}"
    raise ValueError(f"Unsupported DDC level: {level}")


def _coarse_label(label: str, coarse_map: dict[str, str]) -> str:
    if not label:
        return ""
    key = label[0]
    return coarse_map.get(key, "")


def evaluate_model(
    df: pd.DataFrame,
    model_name: str,
    true_col: str,
    pred_col: str,
    raw_col: str,
    normalize_case: bool,
    coarse_enabled: bool,
    coarse_map: dict[str, str],
) -> MetricResult:
    y_true = _normalize(df[true_col], normalize_case)
    y_pred = _normalize(df[pred_col], normalize_case)

    samples = len(df)
    non_empty_mask = y_pred != ""
    non_empty_rate = float(non_empty_mask.mean()) if samples > 0 else 0.0

    true_norm = y_true.map(_extract_ddc_token)
    pred_norm = y_pred.map(_extract_ddc_token)

    exact_match_rate = float((y_true == y_pred).mean()) if samples > 0 else 0.0
    acc_full_norm = (
        float(((true_norm == pred_norm) & true_norm.ne("")).mean()) if samples > 0 else 0.0
    )

    true_3digit = y_true.map(lambda x: _ddc_level_label(x, 3))
    pred_3digit = y_pred.map(lambda x: _ddc_level_label(x, 3))
    acc_3digit = float((true_3digit == pred_3digit).mean()) if samples > 0 else 0.0

    true_2digit = y_true.map(lambda x: _ddc_level_label(x, 2))
    pred_2digit = y_pred.map(lambda x: _ddc_level_label(x, 2))
    acc_2digit = float((true_2digit == pred_2digit).mean()) if samples > 0 else 0.0

    true_1digit = y_true.map(lambda x: _ddc_level_label(x, 1))
    pred_1digit = y_pred.map(lambda x: _ddc_level_label(x, 1))
    acc_1digit = float((true_1digit == pred_1digit).mean()) if samples > 0 else 0.0

    macro_f1 = _safe_f1(y_true.tolist(), y_pred.tolist(), average="macro")
    weighted_f1 = _safe_f1(y_true.tolist(), y_pred.tolist(), average="weighted")

    if coarse_enabled:
        coarse_true = y_true.map(lambda x: _coarse_label(x, coarse_map))
        coarse_pred = y_pred.map(lambda x: _coarse_label(x, coarse_map))
        valid = (coarse_true != "") & (coarse_pred != "")
        coarse_match_rate = (
            float((coarse_true[valid] == coarse_pred[valid]).mean()) if valid.any() else 0.0
        )
    else:
        coarse_match_rate = 0.0

    if raw_col in df.columns:
        raw = df[raw_col].fillna("").astype(str)
        api_error_rate = float(raw.str.startswith("ERROR:").mean()) if samples > 0 else 0.0
    else:
        api_error_rate = 0.0

    return MetricResult(
        model=model_name,
        samples=samples,
        non_empty_rate=non_empty_rate,
        exact_match_rate=exact_match_rate,
        acc_full_norm=acc_full_norm,
        acc_3digit=acc_3digit,
        acc_2digit=acc_2digit,
        acc_1digit=acc_1digit,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        coarse_match_rate=coarse_match_rate,
        api_error_rate=api_error_rate,
    )


def top_mismatches(
    df: pd.DataFrame,
    true_col: str,
    pred_col: str,
    normalize_case: bool,
    top_k: int,
) -> pd.DataFrame:
    out = pd.DataFrame()
    y_true = _normalize(df[true_col], normalize_case)
    y_pred = _normalize(df[pred_col], normalize_case)

    mask = (y_true != "") & (y_pred != "") & (y_true != y_pred)
    if not mask.any():
        out["true_label"] = []
        out["pred_label"] = []
        out["count"] = []
        return out

    pair_df = pd.DataFrame({"true_label": y_true[mask], "pred_label": y_pred[mask]})
    count_df = (
        pair_df.groupby(["true_label", "pred_label"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    return count_df


def to_comparison_dataframe(results: list[MetricResult]) -> pd.DataFrame:
    rows = [r.__dict__ for r in results]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("weighted_f1", ascending=False).reset_index(drop=True)
