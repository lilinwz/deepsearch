#!/usr/bin/env python3
"""Answer one query with MMSeeker."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
load_dotenv(HERE / ".env")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="question for MMSeeker")
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="local question-image path; repeat for multiple images",
    )
    return parser.parse_args()


def main() -> None:
    from openjiuwen_deepsearch.algorithm.mmseeker import build_system

    args = parse_args()
    answer = build_system().run(
        args.query,
        user_img=args.image or None,
    )
    print(answer)


if __name__ == "__main__":
    main()
