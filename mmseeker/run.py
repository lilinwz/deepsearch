#!/usr/bin/env python3
"""Answer one query with MMSeeker."""

from __future__ import annotations

import argparse

from mmseeker.pipeline import build_system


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
    args = parse_args()
    answer = build_system().run(
        args.query,
        user_img=args.image or None,
    )
    print(answer)


if __name__ == "__main__":
    main()
