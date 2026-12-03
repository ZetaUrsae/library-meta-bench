# DDC Consistency Conclusions

- generated_at: 2026-06-18 15:53:52
- analyzed_prediction_timestamp: 20260618_093707

## Key Conclusions
- Overall model leader: `deepseek-v4-pro` has the highest normalized full-DDC consistency (27.58%), and `deepseek-v4-pro` leads at 3-digit consistency (66.97%).
- Overall input leader: `T-S (title + subjects_650)` gives the best normalized full-DDC consistency (19.48%); `T-S (title + subjects_650)` gives the best 3-digit consistency (60.98%).
- Input preference across models: `T-S` is the best normalized full-DDC input for 5/5 models.
- Input sensitivity (3-digit): most sensitive model is `deepseek-v4-flash` (range 10.20 pts), while most stable is `qwen3.6-flash` (range 5.70 pts).
- Granularity gap: average consistency rises from 16.90% at normalized full DDC to 80.00% at 1-digit, a +63.10 point increase.

## Metric Convention
- Use `acc_full_norm` as the aligned full-DDC metric across all reports.
- Treat `exact_match_rate` as a strict raw-string robustness metric.

## Recommendation
- Prioritize input configurations with stronger and more stable 3-digit consistency across models.
- For strict full-DDC use cases, select the model/input pair from the top of full-consistency ranking rather than model-only ranking.
- Keep both full-DDC and 3-digit metrics in model selection to avoid over-optimizing one granularity.
