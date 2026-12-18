#!/usr/bin/env python3
"""Arm a bounded, process-local KFD window for one GPU hitch or queue eviction."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qwen_r9700_lab.radiance_kfd_trace import (
    MAX_SECONDS,
    arm_runtime_capture,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--status-prefix", type=Path, default=Path("/dev/shm/qwen-radiance-fair-public")
    )
    parser.add_argument("--min-round-ms", type=float, default=200)
    parser.add_argument("--expires-in", type=int, default=MAX_SECONDS)
    parser.add_argument(
        "--trigger-on-eviction",
        action="store_true",
        help="also trigger on the first queue eviction; by default evictions are retained as supporting evidence",
    )
    args = parser.parse_args()
    try:
        print(
            arm_runtime_capture(
                args.status_prefix,
                threshold=args.min_round_ms,
                seconds=args.expires_in,
                trigger_on_eviction=args.trigger_on_eviction,
            )
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
