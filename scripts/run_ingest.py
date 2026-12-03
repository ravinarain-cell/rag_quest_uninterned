"""CLI script to ingest all MWI sources, build entity graph & analytical DB, and compute BGE-M3 embeddings."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PlatformConfig
from src.runtime import build_and_persist_index


def main() -> None:
    cfg = PlatformConfig()
    summary = build_and_persist_index(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
