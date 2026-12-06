"""Command-line entry point for the production reconciler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import run_pipeline


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Reconcile the two company registries")
    parser.add_argument("--register-a", type=Path, default=root / "data" / "register_a.csv")
    parser.add_argument("--register-b", type=Path, default=root / "data" / "register_b.csv")
    parser.add_argument("--output", type=Path, default=root / "matches.csv")
    args = parser.parse_args()
    result = run_pipeline(args.register_a, args.register_b, args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
