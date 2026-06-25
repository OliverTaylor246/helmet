#!/usr/bin/env python3
"""Create non-overlapping train/val/test split files for SFCHD."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def make_split(args: argparse.Namespace) -> None:
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    original = yaml.safe_load((source / "data.yaml").read_text())

    train = read_lines(source / "train.txt")
    eval_pool = read_lines(source / "val.txt")

    if args.test_count >= len(eval_pool):
        raise SystemExit(f"--test-count must be less than eval pool size ({len(eval_pool)})")

    rng = random.Random(args.seed)
    shuffled = eval_pool[:]
    rng.shuffle(shuffled)

    test = sorted(shuffled[: args.test_count])
    val = sorted(shuffled[args.test_count :])

    split_dir = output / "splits"
    write_lines(split_dir / "train.txt", train)
    write_lines(split_dir / "val.txt", val)
    write_lines(split_dir / "test.txt", test)

    data = {
        "path": str(source),
        "train": str(split_dir / "train.txt"),
        "val": str(split_dir / "val.txt"),
        "test": str(split_dir / "test.txt"),
        "names": original["names"],
    }
    (output / "data.sfchd.helmet.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    print(f"wrote {output / 'data.sfchd.helmet.yaml'}")
    print(f"train={len(train)} val={len(val)} test={len(test)}")
    print(f"overlap train/val={len(set(train) & set(val))}")
    print(f"overlap train/test={len(set(train) & set(test))}")
    print(f"overlap val/test={len(set(val) & set(test))}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a larger real SFCHD test split.")
    parser.add_argument("--source", default="datasets/SFCHD")
    parser.add_argument("--output", default=".")
    parser.add_argument("--test-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=23)
    return parser.parse_args()


if __name__ == "__main__":
    make_split(parse_args())
