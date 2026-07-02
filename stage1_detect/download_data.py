"""Download the Stage-1 grape detection dataset from Roboflow Universe.

Reads ROBOFLOW_API_KEY from the repo-root .env (gitignored, never committed).

Usage:
    python stage1_detect/download_data.py            # probe: show project info only
    python stage1_detect/download_data.py --download # download the latest version
"""
import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from roboflow import Roboflow

REPO = Path(__file__).resolve().parent.parent
load_dotenv(REPO / ".env")

WORKSPACE = "uvas-2"
PROJECT = "grape-detection-cyt"
FMT = "yolov11"
OUT = REPO / "data" / "detect"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()

    rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
    project = rf.workspace(WORKSPACE).project(PROJECT)

    info = {k: project.__dict__.get(k) for k in ("name", "type", "classes", "license")}
    print(json.dumps(info, indent=2, default=str))
    versions = project.versions()
    for v in versions:
        print("VERSION:", getattr(v, "version", None), "| images:", getattr(v, "images", None))

    if args.download:
        latest = versions[0]
        vnum = str(getattr(latest, "version", "")).rstrip("/").split("/")[-1]
        dest = OUT / f"{PROJECT}-v{vnum}"
        print(f"\nDownloading v{vnum} as {FMT} -> {dest}")
        OUT.mkdir(parents=True, exist_ok=True)
        latest.download(FMT, location=str(dest))
        print("Done.")


if __name__ == "__main__":
    main()
