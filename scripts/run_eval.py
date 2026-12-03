"""Run the 6-way ablation study and end-to-end investigation benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PlatformConfig
from src.evaluation.evaluator import run_ablation_and_benchmark


def main() -> None:
    cfg = PlatformConfig()
    out_path = cfg.artifacts_dir / "evaluation_report.json"
    report = run_ablation_and_benchmark(cfg, save_path=out_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
