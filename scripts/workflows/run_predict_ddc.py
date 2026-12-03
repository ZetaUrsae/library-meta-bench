from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from llm_book_classify_verify.predict import run_ddc_prediction

if __name__ == "__main__":
    root = PROJECT_ROOT
    parser = argparse.ArgumentParser(description="Run the DDC prediction workflow.")
    parser.add_argument(
        "--config",
        default="configs/predict_ddc.yaml",
        help="Prediction config path (relative to project root or absolute).",
    )
    args = parser.parse_args()

    config = Path(args.config)
    if not config.is_absolute():
        config = root / config
    result = run_ddc_prediction(config_path=config, project_root=root)

    print("DDC prediction completed.")
    print(f"Summary: {result['summary']}")
    print(f"Manifest: {result['manifest']}")
    print("Output files:")
    for path in result["output_files"]:
        print(f"- {path}")
