"""Bucket-level DDC accuracy and field-gain analysis.

All figures are recomputed from raw prediction CSVs on the same 1,000 books.
Two outputs:
  1) per-bucket 3-digit accuracy for T and T+S, by model
  2) T+S minus T gain per bucket, with a test of whether abstract classes
     (000-199, 300-399) benefit more than technical classes (500-699)

Run:
    python scripts/model_analysis/analyze_ddc_by_bucket.py
"""
from __future__ import annotations

import csv
import glob
import os
import re
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
TRUTH_PATH = BASE / "data/aliyun_bailian_20260618/ddc_predictions_model-deepseek-v4-pro_variant-t_20260618_093707.csv"

# Models included in analysis (post-consolidation, exclusions applied).
API_FILES = {
    # model: (T file, T+S file)
    "deepseek-v4-flash": (
        "data/aliyun_bailian_20260618/ddc_predictions_model-deepseek-v4-flash_variant-t_20260618_093707.csv",
        "data/aliyun_bailian_20260618/ddc_predictions_model-deepseek-v4-flash_variant-t-s_20260618_093707.csv",
    ),
    "deepseek-v4-pro": (
        "data/aliyun_bailian_20260618/ddc_predictions_model-deepseek-v4-pro_variant-t_20260618_093707.csv",
        "data/aliyun_bailian_20260618/ddc_predictions_model-deepseek-v4-pro_variant-t-s_20260618_093707.csv",
    ),
    "deepseek-v4.1-flash": (
        "data/aliyun_bailian_20261202/ddc_predictions_model-deepseek-v4.1-flash_variant-t_20261202_175322.csv",
        "data/aliyun_bailian_20261202/ddc_predictions_model-deepseek-v4.1-flash_variant-t-s_20261202_175322.csv",
    ),
    "deepseek-v4.1-flash-1017": (
        "data/aliyun_bailian_20261202/ddc_predictions_model-deepseek-v4.1-flash-1017_variant-t_20261202_171156.csv",
        "data/aliyun_bailian_20261202/ddc_predictions_model-deepseek-v4.1-flash-1017_variant-t-s_20261202_171156.csv",
    ),
    "kimi-k3.1-pro": (
        "data/aliyun_bailian_20261202/ddc_predictions_model-kimi-k3.1-pro_variant-t_20261202_175312.csv",
        "data/aliyun_bailian_20261202/ddc_predictions_model-kimi-k3.1-pro_variant-t-s_20261202_175312.csv",
    ),
    "qwen3.6-flash": (
        "data/aliyun_bailian_20260618/ddc_predictions_model-qwen3.6-flash_variant-t_20260618_093707.csv",
        "data/aliyun_bailian_20260618/ddc_predictions_model-qwen3.6-flash_variant-t-s_20260618_093707.csv",
    ),
    "qwen3.6-max": (
        "data/aliyun_bailian_20260618/ddc_predictions_model-qwen3.6-max-preview_variant-t_20260618_093707.csv",
        "data/aliyun_bailian_20260618/ddc_predictions_model-qwen3.6-max-preview_variant-t-s_20260618_093707.csv",
    ),
    "qwen3.6-plus": (
        "data/aliyun_bailian_20260618/ddc_predictions_model-qwen3.6-plus_variant-t_20260618_093707.csv",
        "data/aliyun_bailian_20260618/ddc_predictions_model-qwen3.6-plus_variant-t-s_20260618_093707.csv",
    ),
    "qwen4-max": (
        "data/aliyun_bailian_20261202/ddc_predictions_model-qwen4-max_variant-t_20261202_162120.csv",
        "data/aliyun_bailian_20261202/ddc_predictions_model-qwen4-max_variant-t-s_20261202_162120.csv",
    ),
}

# Legacy qwen3.5-flash predictions are archived outside the repository.
# Supply both paths via environment variables to include this model.
_LEGACY_QWEN35_T = os.getenv("CORNELL_LEGACY_QWEN35_T", "").strip()
_LEGACY_QWEN35_TS = os.getenv("CORNELL_LEGACY_QWEN35_TS", "").strip()
if _LEGACY_QWEN35_T and _LEGACY_QWEN35_TS:
    API_FILES["qwen3.5-flash"] = (_LEGACY_QWEN35_T, _LEGACY_QWEN35_TS)
else:
    print(
        "[INFO] qwen3.5-flash skipped; set CORNELL_LEGACY_QWEN35_T and "
        "CORNELL_LEGACY_QWEN35_TS to include it."
    )

WB_FILES = {
    "Hy4 flash": (
        "data/workbuddy_20261202/hy4-flash/T/agent_full_T.csv",
        "data/workbuddy_20261202/hy4-flash/TS/agent_full_TS.csv",
    ),
    "GLM-5.3-Flash": (
        "data/workbuddy_20261202/glm-5.3-flash/T/agent_full_T.csv",
        "data/workbuddy_20261202/glm-5.3-flash/TS/agent_full_TS.csv",
    ),
}


def d3(value: str) -> str:
    match = re.search(r"\d[\d./]*", str(value).upper())
    if not match:
        return ""
    token = match.group(0).replace("/", "").strip(".")
    number = re.match(r"\d+(?:\.\d+)?", token)
    if not number:
        return ""
    n = int(float(number.group(0)))
    return f"{n:03d}" if 0 <= n <= 999 else ""


def bucket(value: str) -> int:
    code = d3(value)
    return int(code[0]) if code else -1


def load(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["record_id"]: row for row in csv.DictReader(handle)}


def load_all() -> tuple[dict, dict]:
    truth_rows = load(TRUTH_PATH)
    truth = {rid: d3(row["true_label"]) for rid, row in truth_rows.items()}
    buckets = {rid: bucket(row["true_label"]) for rid, row in truth_rows.items()}
    return truth, buckets


def model_correct(path_t: str, path_ts: str, truth: dict) -> tuple[dict[int, bool], dict[int, bool]]:
    rows_t = load(BASE / path_t)
    rows_ts = load(BASE / path_ts)
    ok_t = {rid: d3(row.get("pred_label", "")) == truth[rid] for rid, row in rows_t.items() if rid in truth}
    ok_ts = {rid: d3(row.get("pred_label", "")) == truth[rid] for rid, row in rows_ts.items() if rid in truth}
    return ok_t, ok_ts


def two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided z for difference of proportions (pooled SE)."""
    import math
    if n1 == 0 or n2 == 0:
        return 1.0
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = abs(p1 - p2) / se
    return math.erfc(z / math.sqrt(2))


def main() -> None:
    truth, buckets = load_all()
    models = {**API_FILES, **WB_FILES}

    # === Table 1: per-bucket accuracy (T and T+S) ===
    print("=== Per-bucket 3-digit accuracy: T / T+S ===\n")
    print(f"{'model':26s}" + "".join(f"{f'{b}xx':>13s}" for b in range(10)))
    per_model: dict[str, tuple[dict, dict]] = {}
    for name, (f_t, f_ts) in models.items():
        ok_t, ok_ts = model_correct(f_t, f_ts, truth)
        per_model[name] = (ok_t, ok_ts)
        cells = []
        for b in range(10):
            ids = [rid for rid in ok_t if buckets[rid] == b]
            ct = sum(ok_t[r] for r in ids)
            cts = sum(ok_ts[r] for r in ids)
            cells.append(f"{ct:3d}/{cts:3d}")
        print(f"{name:26s}" + "".join(f"{c:>13s}" for c in cells))

    # === Table 2: T+S minus T gain per bucket ===
    print("\n=== Field gain (T+S minus T), percentage points ===\n")
    print(f"{'model':26s}" + "".join(f"{f'{b}xx':>8s}" for b in range(10)) + f"{'overall':>10s}")
    gains: dict[str, dict[int, float]] = {}
    for name, (ok_t, ok_ts) in per_model.items():
        g = {}
        for b in range(10):
            ids = [rid for rid in ok_t if buckets[rid] == b]
            g[b] = (sum(ok_ts[r] for r in ids) - sum(ok_t[r] for r in ids)) / len(ids) * 100
        gains[name] = g
        overall = sum(sum(ok_ts[r] for r in ok_t if buckets[r] == b) - sum(ok_t[r] for r in ok_t if buckets[r] == b) for b in range(10)) / len(ok_t) * 100
        print(f"{name:26s}" + "".join(f"{g[b]:+8.0f}" for b in range(10)) + f"{overall:+10.1f}")

    # === Hypothesis: abstract classes benefit more than technical classes ===
    print(f"\n=== Gain by class type (pooled across {len(models)} models) ===\n")
    abstract_buckets = [0, 1, 3]   # 000-199, 300-399
    technical_buckets = [5, 6]     # 500-699
    k_a = n_a = k_t = n_t = 0
    for name, (ok_t, ok_ts) in per_model.items():
        for b, target_a, target_t in [(0, "a", ""), (1, "a", ""), (3, "a", ""), (5, "", "t"), (6, "", "t")]:
            ids = [rid for rid in ok_t if buckets[rid] == b]
            switched = sum(1 for r in ids if not ok_t[r] and ok_ts[r])
            lost = sum(1 for r in ids if ok_t[r] and not ok_ts[r])
            if target_a:
                k_a += switched; n_a += switched + lost
            else:
                k_t += switched; n_t += switched + lost
    print(f"  abstract buckets (000-199,300-399): gain {k_a}/{n_a} = {k_a/n_a:.1%} of discordant pairs")
    print(f"  technical buckets (500-699):        gain {k_t}/{n_t} = {k_t/n_t:.1%} of discordant pairs")
    p = two_proportion_z(k_a, n_a, k_t, n_t)
    print(f"  two-proportion z test p = {p:.4f} {'SIGNIFICANT' if p < 0.05 else 'not significant'}")


if __name__ == "__main__":
    main()
