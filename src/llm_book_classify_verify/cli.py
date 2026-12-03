from __future__ import annotations

import argparse
from pathlib import Path

from .config import dump_effective_config, load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LLM-based book classification toolkit (prediction + analysis)"
    )
    parser.add_argument(
        "--task",
        choices=["analyze", "predict", "train-ml"],
        default="analyze",
        help="Task to run: analyze (default), predict, or train-ml",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Config path. Defaults: analyze->configs/default.yaml, predict->configs/predict_ddc.yaml",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Optional profile name for train-ml configs that define profiles.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    project_root = Path.cwd()
    if args.task == "train-ml":
        from .ml_baselines import run_ml_baselines

        cfg = Path(args.config) if args.config else Path("configs/train_ml_baselines_profiles.yaml")
        if not cfg.is_absolute():
            cfg = project_root / cfg

        result = run_ml_baselines(
            config_path=cfg,
            project_root=project_root,
            profile=args.profile,
        )
        print("ML baseline training completed.")
        print(f"Summary: {result['summary']}")
        print(f"Score table: {result['score_table']}")
        print("Output files:")
        for path in result["output_files"]:
            print(f"- {path}")
        return

    if args.task == "predict":
        from .predict import run_ddc_prediction

        cfg = Path(args.config) if args.config else Path("configs/predict_ddc.yaml")
        if not cfg.is_absolute():
            cfg = project_root / cfg

        result = run_ddc_prediction(config_path=cfg, project_root=project_root)
        print("DDC prediction completed.")
        print(f"Summary: {result['summary']}")
        print("Output files:")
        for path in result["output_files"]:
            print(f"- {path}")
        return

    cfg = Path(args.config) if args.config else Path("configs/default.yaml")
    if not cfg.is_absolute():
        cfg = project_root / cfg

    from .analyze import run_analysis, save_reports

    config = load_config(cfg)
    comparison_df, mismatch_df = run_analysis(config=config, project_root=project_root)
    comparison_path, mismatch_path = save_reports(
        comparison_df=comparison_df,
        mismatch_df=mismatch_df,
        config=config,
        project_root=project_root,
    )

    print("Analysis completed.")
    print(f"Comparison report: {comparison_path}")
    print(f"Top mismatches: {mismatch_path}")
    print("Effective config summary:")
    print(dump_effective_config(config))


if __name__ == "__main__":
    main()
