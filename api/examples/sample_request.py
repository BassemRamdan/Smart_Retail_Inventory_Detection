"""Example script to send a shelf photo to the running FastAPI service."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Send a sample shelf photo to /predict.")
    parser.add_argument("image_path", type=Path, help="Path to a JPEG or PNG shelf photo.")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8000/predict")
    parser.add_argument("--threshold", type=int, default=10)
    args = parser.parse_args()

    with args.image_path.open("rb") as fh:
        response = httpx.post(
            args.url,
            files={"file": (args.image_path.name, fh, "image/jpeg")},
            data={"low_stock_threshold": str(args.threshold)},
            timeout=60.0,
        )
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    main()
