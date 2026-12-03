# LLM DDC Classification Accuracy — Unified Summary (API + WorkBuddy routes)

Generated 2026-12-02. All figures recomputed from raw prediction CSVs with one shared rule; metric tables from individual runs were **not** reused.

## Unified table — all batches and modes

| Model | T | T+A | T+P | T+S | Date | Mode |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| deepseek-v4-flash | 53.2% | 58.3% | 55.4% | 63.4% | 2026-06-18 | API |
| deepseek-v4-pro | 63.1% | 68.5% | 65.2% | 71.1% | 2026-06-18 | API |
| deepseek-v4.1-flash | 54.0% | 61.9% | 57.0% | 66.2% | 2026-12-02 | API |
| deepseek-v4.1-flash-1017 | 54.6% | 63.3% | 57.5% | 66.1% | 2026-12-02 | API |
| kimi-k3.1-pro | 58.9% | 65.0% | 60.9% | 68.5% | 2026-12-02 | API |
| qwen3.5-flash | 39.6% | 46.3% | 40.9% | 46.3% | 2026-04 | API |
| qwen3.6-flash | 42.7% | 46.4% | 42.0% | 47.7% | 2026-06-18 | API |
| qwen3.6-max | 57.1% | 61.7% | 58.5% | 64.0% | 2026-06-18 | API |
| qwen3.6-plus | 52.1% | 56.4% | 52.6% | 58.7% | 2026-06-18 | API |
| qwen4-max | 58.9% | 64.8% | 61.3% | 68.1% | 2026-12-02 | API |
| Hy4 flash | 52.7% | 52.7% | 53.7% | 62.4% | 2026-12-02 | WorkBuddy |
| GLM-5.3-Flash | 57.3% | 60.4% | 57.9% | 63.9% | 2026-12-02 | WorkBuddy |

Date = run date of the predictions. Mode = `API` (direct API call via `predict.py`) or `WorkBuddy` (agent classification in a WorkBuddy conversation window). All rows share the same 1,000 books and the same 3-digit DDC metric. Rows are grouped by model family (deepseek, kimi, qwen, then WorkBuddy models), and within a family ordered by version and date. `qwen3.6-max` is the model formerly labelled `qwen3.6-max-preview`.

## Common evaluation protocol

- **Books**: the same 1,000 books in every cell (`data/sample/cornell_sample_equal_ddc_100_plus5fields.csv`; 10 DDC hundred-buckets × 100 books, English only).
- **Ground truth**: `ddc_raw` from the 2026-06-18 reference file, normalized to 3-digit DDC (slash-separated and decimal forms handled, e.g. `282/.42/09045` → `282`).
- **Metric**: exact match at 3-digit DDC. Values shown as accuracy (count/1000).
- **Variants**: T = title; T+A = + abstract; T+P = + publisher; T+S = + subjects_650.

## Batch definition (post-consolidation)

| Batch | Label | Models retained |
|---|---|---|
| 1 | Early exploration (2026-04-25 + 2026-04-27) | `qwen3.5-flash` only |
| 2 | 2026-06-18 | 5 models |
| 3 | 2026-12-02 formal scoring | 5 models |

Batch 1 consolidation rules applied:
- The 2026-04-25 and 2026-04-27 runs are treated as one batch.
- `qwen3.5-flash-2026-02-23` (04-25) and `qwen3.5-flash` (04-27) are treated as the same model.
- The T value for `qwen3.5-flash` is taken from the 04-25 snapshot run; T+A / T+P / T+S come from the 04-27 run.
- All other models from those two runs are **excluded from analysis** (archived to E drive).

## Batch 1 — Early exploration (qwen3.5-flash)

| Model | T | T+A | T+P | T+S |
|---|---:|---:|---:|---:|
| qwen3.5-flash | 39.6% (396) | 46.3% (463) | 40.9% (409) | 46.3% (463) |

Note: T and T+A/T+P/T+S originate from two different runs of the same model (see consolidation rules).

## Batch 2 — 2026-06-18

| Model | T | T+A | T+P | T+S |
|---|---:|---:|---:|---:|
| deepseek-v4-flash | 53.2% (532) | 58.3% (583) | 55.4% (554) | 63.4% (634) |
| deepseek-v4-pro | 63.1% (631) | 68.5% (685) | 65.2% (652) | 71.1% (711) |
| qwen3.6-flash | 42.7% (427) | 46.4% (464) | 42.0% (420) | 47.7% (477) |
| qwen3.6-max | 57.1% (571) | 61.7% (617) | 58.5% (585) | 64.0% (640) |
| qwen3.6-plus | 52.1% (521) | 56.4% (564) | 52.6% (526) | 58.7% (587) |

## Batch 3 — 2026-12-02 formal scoring

| Model | T | T+A | T+P | T+S |
|---|---:|---:|---:|---:|
| deepseek-v4.1-flash | 54.0% (540) | 61.9% (619) | 57.0% (570) | 66.2% (662) |
| deepseek-v4.1-flash-1017 | 54.6% (546) | 63.3% (633) | 57.5% (575) | 66.1% (661) |
| kimi-k3.1-pro | 58.9% (589) | 65.0% (650) | 60.9% (609) | 68.5% (685) |
| qwen4-max | 58.9% (589) | 64.8% (648) | 61.3% (613) | 68.1% (681) |

Note: `qwen3.8-omni-flash` was run but is **excluded from analysis**. Its predictions were archived to `E:/Cornell University Library/archive_20261202/qwen38_excluded/` on 2026-12-02; its summary file remains in `data/aliyun_bailian_20261202/`.

Note: `deepseek-v4.1-flash-1017` is a separate model on the platform with an independent token quota; it is not an alias of `deepseek-v4.1-flash`.

## WorkBuddy conversation-window runs (separate route)

These two runs use the **same 1,000 books and the same variant definitions**, but classification was performed by an agent in a WorkBuddy conversation window rather than by a direct API call. The underlying models are not the same as any of the API-route models, so cross-route differences are confounded by both model and interaction mode. Within-route variant comparisons remain valid.

| Model | T | T+A | T+P | T+S |
|---|---:|---:|---:|---:|
| Hy4 flash | 52.7% (527) | 52.7% (527) | 53.7% (537) | 62.4% (624) |
| GLM-5.3-Flash | 57.3% (573) | 60.4% (604) | 57.9% (579) | 63.9% (639) |

Note: for Hy4 flash, T and T+A are identical (52.7%) — adding the abstract produced no gain at all. GLM-5.3-Flash does gain from the abstract (+3.1pp over T).

## Observations

- T+S is the best variant for all 12 models across both routes, without exception.
- T+P is the weakest or second-weakest variant in almost every model.
- Best overall: deepseek-v4-pro T+S = 71.1% (batch 2, API route).
- Batch 3 models cluster around 66–68% at T+S, below the batch-2 leader.
- The early-generation model (batch 1, qwen3.5-flash) sits 15–25pp below the leaders.
- In the WorkBuddy route, GLM-5.3-Flash outperforms Hy4 flash in all four variants (gaps 1.5–7.7pp).

## Bucket-level analysis

Full per-bucket tables are in `ddc_bucket_analysis_20261202.txt` (generated by `scripts/model_analysis/analyze_ddc_by_bucket.py`). Key findings:

- **Bucket difficulty varies less for strong API models than for agent models.** deepseek-v4-pro (T) ranges 57–71% across the 10 buckets (14pp spread); Hy4 flash ranges 40–64% (24pp) and GLM-5.3-Flash 49–68% (19pp).
- **300-399 (social sciences) is the weakest bucket for Hy4 flash** at 40% (T), 20pp below the API leader — the main source of its overall gap.
- **800-899 (literature) is a relative strength for GLM-5.3-Flash** at 68% (T), nearly matching the API leader (71%).
- **Adding subject headings (T+S vs T) helps in almost every bucket for every model**, but the 900-999 bucket is a consistent exception: 8 of 12 models show a *negative* gain there (e.g. qwen3.6-max −10pp, qwen3.6-flash −9pp).
- **Hypothesis test**: the prediction that subject headings help abstract classes (000-199, 300-399) more than technical classes (500-699) was **not supported**. Among discordant pairs, gain was 72.5% vs 76.6% respectively, two-proportion z test p = 0.148 (n.s.). Field gain appears broadly uniform across DDC domains rather than concentrated in abstract classes.

## Source files

- Batch 1: archived to `E:/Cornell University Library/CornellLibraryMetadataLab_outputs_backup/...`
- Batch 2: `data/aliyun_bailian_20260618/`
- Batch 3: `data/aliyun_bailian_20261202/`
- WorkBuddy route: `data/workbuddy_20261202/hy4-flash/`, `data/workbuddy_20261202/glm-5.3-flash/`
