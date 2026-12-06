"""Command-line entry point for the production reconciler."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconcile two company registries into a headerless CSV of record-ID pairs"
    )
    parser.add_argument("register_a", type=Path, help="path to register A CSV")
    parser.add_argument("register_b", type=Path, help="path to register B CSV")
    parser.add_argument("output", type=Path, help="path for the headerless match-pair CSV")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    for label, path in (("register A", args.register_a), ("register B", args.register_b)):
        if not path.is_file():
            parser.error(f"{label} input is not a file: {path}")

    resolved_output = args.output.resolve()
    if resolved_output in (args.register_a.resolve(), args.register_b.resolve()):
        parser.error("output path must not overwrite either registry input")

    try:
        result = run_pipeline(args.register_a, args.register_b, args.output)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"reconciler: error: {exc}", file=sys.stderr)
        return 1

    # Diagnostics stay off stdout and, especially, out of matches.csv.
    print(json.dumps(result, sort_keys=True), file=sys.stderr)
    return 0
