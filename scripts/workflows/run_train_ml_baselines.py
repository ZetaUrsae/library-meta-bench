from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run traditional ML baseline training")
    parser.add_argument(
        "--config",
        default='configs/train_ml_baselines_profiles.yaml',
        help="Path to training config file",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Optional profile name when config defines profiles.",
    )
    return parser.parse_args()


def load_run_ml_baselines():
    module_path = SRC_PATH / "llm_book_classify_verify" / "ml_baselines.py"
    spec = importlib.util.spec_from_file_location("ml_baselines_local", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load ml_baselines module")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.run_ml_baselines


if __name__ == "__main__":
    run_ml_baselines = load_run_ml_baselines()

    args = parse_args()
    root = PROJECT_ROOT
    config = Path(args.config)
    if not config.is_absolute():
        config = root / config

    result = run_ml_baselines(
        config_path=config,
        project_root=root,
        profile=args.profile,
    )
    print("ML baseline training completed.")
    print(f"Summary: {result['summary']}")
    print(f"Score table: {result['score_table']}")
    print("Output files:")
    for path in result["output_files"]:
        print(f"- {path}")
