#!/usr/bin/env python3
"""Explicit real-video test entry; uses the same CLI and evaluation as pipeline.py test."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Pipeline.pipeline import main as pipeline_main


def main(argv=None):
    # Pull global options out so the remaining arguments go to the test subcommand.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    options, rest = parser.parse_known_args(argv)
    args = []
    for key in ("config", "device", "checkpoint"):
        value = getattr(options, key)
        if value is not None:
            args.extend(["--" + key, value])
    return pipeline_main(args + ["test"] + rest)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
