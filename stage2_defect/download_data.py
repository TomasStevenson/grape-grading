"""Download the Stage-2 grape defect dataset from Roboflow Universe.

Proxy dataset (the on-domain Table-Grape Anomaly set from arXiv 2412.12949 is
request-only): `grapes-xpaom/grapes-dataset` — object detection with grape
condition classes. We use it for a good-vs-defect classifier by cropping boxes:
  defect = {Rotten_Grapes, Spotted_Grapes}   good = {Ripe_Grapes, unripe_Grapes}

Reads ROBOFLOW_API_KEY from the repo-root .env (gitignored, never committed).

Usage:
    python stage2_defect/download_data.py            # probe: show project info
    python stage2_defect/download_data.py --download # download the dataset
"""
import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from roboflow import Roboflow

REPO = Path(__file__).resolve().parent.parent
load_dotenv(REPO / ".env")

WORKSPACE = "grapes-xpaom"
PROJECT = "grapes-dataset"
VERSION = 6
FMT = "yolov11"
OUT = REPO / "data" / "defect"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()

    rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
    project = rf.workspace(WORKSPACE).project(PROJECT)

    info = {k: project.__dict__.get(k) for k in ("name", "type", "classes")}
    print(json.dumps(info, indent=2, default=str))

    if args.download:
        dest = OUT / f"{PROJECT}-v{VERSION}"
        print(f"\nDownloading v{VERSION} as {FMT} -> {dest}")
        OUT.mkdir(parents=True, exist_ok=True)
        project.version(VERSION).download(FMT, location=str(dest))
        print("Done.")


if __name__ == "__main__":
    main()
