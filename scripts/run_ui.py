from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Danny UI static server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", type=int, default=5500, help="Port to bind.")
    parser.add_argument(
        "--dir",
        default="ui",
        help="Directory to serve (defaults to project ui/).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ui_dir = Path(args.dir).resolve()
    if not ui_dir.exists():
        raise SystemExit(f"UI directory not found: {ui_dir}")

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *handler_args, **handler_kwargs):
            super().__init__(*handler_args, directory=str(ui_dir), **handler_kwargs)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Danny UI running at http://{args.host}:{args.port}")
    print(f"Serving directory: {ui_dir}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
