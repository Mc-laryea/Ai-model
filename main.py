#!/usr/bin/env python3
"""Backward-compatible command entry point.

Preferred commands:
  python train.py
  python inference.py --source webcam --mode recognize

Legacy commands remain supported:
  python main.py enroll
  python main.py run --source webcam --mode recognize
"""
from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) < 2:
        print(
            "Usage:\n"
            "  python train.py [training options]\n"
            "  python inference.py [inference options]\n"
            "Legacy: python main.py enroll | run [options]"
        )
        return 2

    command, *remaining = sys.argv[1:]
    if command in {"enroll", "train"}:
        import train
        sys.argv = ["train.py", *remaining]
        return train.main()
    if command in {"run", "infer", "inference"}:
        import inference
        sys.argv = ["inference.py", *remaining]
        return inference.main()

    print(f"Unknown command: {command}. Use 'enroll' or 'run'.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
