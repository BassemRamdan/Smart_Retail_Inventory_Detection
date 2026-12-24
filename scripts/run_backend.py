"""Launch the Smart Retail Inventory Detection FastAPI + Web UI server cleanly."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.core.config import load_dotenv_if_present  # noqa: E402


def main() -> None:
    load_dotenv_if_present(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run Smart Retail Inventory Detection FastAPI server")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    os.chdir(ROOT)
    uvicorn.run("api.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
