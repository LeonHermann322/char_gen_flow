#!/usr/bin/env python3
"""Step 1 of char_gen_flow: initialize a character run.

Takes a reference portrait and creates an isolated run folder under the runs
root with a unique id. The run folder holds everything later steps exchange:
a copy of the reference image and a run.json describing the character.

Usage:
    python steps/init_run.py -i <reference image> [-o <runs root>] [--trigger "word"]

    -i / --input    reference portrait (png/jpg/jpeg/webp)
    -o / --output   runs root folder (default: <repo>/runs)
    --trigger       trigger word for the training captions (optional; stored
                    in run.json and used by step 4 unless overridden)
"""
import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lib.prompts import char_key  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input", required=True, help="reference portrait image")
    ap.add_argument("-o", "--output", default=str(REPO / "runs"),
                    help="runs root folder (default: <repo>/runs)")
    ap.add_argument("--trigger", default="",
                    help="trigger word for training captions (stored in run.json)")
    args = ap.parse_args()

    ref = Path(args.input)
    if not ref.exists():
        raise SystemExit(f"reference image not found: {ref}")
    if ref.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        raise SystemExit(f"unsupported reference format: {ref.suffix}")

    runs_root = Path(args.output)
    runs_root.mkdir(parents=True, exist_ok=True)

    key = char_key(ref)
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    run_id = f"{key}_{stamp}"
    while (runs_root / run_id).exists():          # same second, same ref
        run_id += "a"
    run_dir = runs_root / run_id
    run_dir.mkdir()

    ref_copy = run_dir / ref.name
    shutil.copy2(ref, ref_copy)

    meta = {
        "run_id": run_id,
        "key": key,
        "created": stamp,
        "reference": ref_copy.name,
        "trigger": args.trigger,
    }
    (run_dir / "run.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    print(f"run folder: {run_dir}")
    print(f"  reference: {ref_copy}")
    print(f"  key:       {key}")
    if args.trigger:
        print(f"  trigger:   {args.trigger}")
    print("pass this folder to step 2 with -i.")


if __name__ == "__main__":
    main()
