#!/usr/bin/env python3
"""Generate multimodal queries from a JSONL file of text queries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.config import config
from data.evidence import SearchCreditsExhaustedError
from data.pipeline import QueryGenerationPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=config.output_root / "generated_queries.jsonl",
    )
    args = parser.parse_args()
    if args.output.exists() and args.input.samefile(args.output):
        parser.error("--input and --output must refer to different files")
    return args


def main() -> None:
    args = parse_args()
    pipeline = QueryGenerationPipeline(
        output_root=args.output.parent,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input.open(encoding="utf-8") as source,
        args.output.open("w", encoding="utf-8") as destination,
    ):
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON at {args.input}:{line_number}"
                ) from exc
            try:
                result = pipeline.process(sample)
            except SearchCreditsExhaustedError:
                raise
            except Exception as exc:  # noqa: BLE001
                result = {
                    "id": sample.get("id")
                    if isinstance(sample, dict)
                    else None,
                    "status": "error",
                    "reason": str(exc),
                    "error_type": type(exc).__name__,
                }
            destination.write(
                json.dumps(result, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
            destination.flush()
            print(
                result.get("rewritten_question")
                or result.get("reason")
                or result["status"],
                flush=True,
            )


if __name__ == "__main__":
    main()
