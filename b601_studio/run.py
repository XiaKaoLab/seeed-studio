"""One-command launcher for Seeed Studio reBot Arm B601-RS Control Studio."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Seeed Studio reBot Arm B601-RS Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8601, help="Bind port (default: 8601)")
    args = parser.parse_args()

    print(f"\n  B601-RS Control Studio running at http://{args.host}:{args.port}\n")
    uvicorn.run(
        "b601_studio.backend.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
