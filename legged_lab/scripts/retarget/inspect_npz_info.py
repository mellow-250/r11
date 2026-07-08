#!/usr/bin/env python3
"""
Inspect npz motion files and print each field's dtype, shape, and brief content.

Default usage checks the Dex walk/run dataset and the r11 npz dataset:
    conda run -n dyhlab python legged_lab/scripts/retarget/inspect_npz_info.py

You can also inspect custom files or directories:
    conda run -n dyhlab python legged_lab/scripts/retarget/inspect_npz_info.py /path/to/data_dir /path/to/file.npz
"""

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATHS = [
    REPO_ROOT / "legged_lab/envs/Dex/datasets/motion_walk&run",
    REPO_ROOT / "/home/mig/run/r11_a2/motion/npz/29",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print field information for npz motion files.")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=DEFAULT_PATHS,
        help="npz files or directories containing npz files. Defaults to Dex and r11 dataset directories.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search directories recursively for .npz files.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5,
        help="Number of flattened values to print for non-scalar arrays.",
    )
    parser.add_argument(
        "--no-sample",
        action="store_true",
        help="Only print field names, dtypes, and shapes.",
    )
    return parser.parse_args()


def iter_npz_files(paths: Iterable[Path], recursive: bool) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        path = path.expanduser()
        if path.is_file() and path.suffix == ".npz":
            files.append(path)
        elif path.is_dir():
            pattern = "**/*.npz" if recursive else "*.npz"
            files.extend(sorted(path.glob(pattern)))
        else:
            print(f"[WARN] Skip missing or non-npz path: {path}")
    return sorted(files)


def format_scalar(array: np.ndarray) -> str:
    try:
        return repr(array.item())
    except Exception as exc:
        return f"<failed to read scalar: {exc}>"


def format_sample(array: np.ndarray, sample_size: int) -> str:
    if sample_size <= 0:
        return "[]"
    try:
        flat = array.reshape(-1)
        return repr(flat[:sample_size].tolist())
    except Exception as exc:
        return f"<failed to read sample: {exc}>"


def print_npz_info(path: Path, sample_size: int, no_sample: bool) -> None:
    print(f"\nFILE: {path}")
    with np.load(path, allow_pickle=True) as data:
        if not data.files:
            print("  <empty npz>")
            return

        for key in data.files:
            value = data[key]
            print(f"  {key}: dtype={value.dtype}, shape={value.shape}", end="")
            if not no_sample:
                if value.shape == ():
                    print(f", value={format_scalar(value)}")
                else:
                    print(f", sample={format_sample(value, sample_size)}")
            else:
                print()


def main() -> None:
    args = parse_args()
    files = iter_npz_files(args.paths, args.recursive)
    if not files:
        print("No .npz files found.")
        return

    print(f"Found {len(files)} npz files.")
    for path in files:
        print_npz_info(path, args.sample_size, args.no_sample)


if __name__ == "__main__":
    main()
