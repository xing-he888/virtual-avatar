"""Launch the lightweight 3D campus map demo with WALL-E walking on it."""

from __future__ import annotations

import functools
import http.server
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "campus"
PAGE = "campus_map.html"
PORT = 8765


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass


class ReusableServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


def find_server(start_port: int = PORT) -> tuple[ReusableServer, int]:
    handler = functools.partial(QuietHandler, directory=str(ROOT))
    for port in range(start_port, start_port + 20):
        try:
            return ReusableServer(("127.0.0.1", port), handler), port
        except OSError:
            continue
    raise RuntimeError(f"No free port found in range {start_port}-{start_port + 19}")


def main() -> None:
    if not (ROOT / PAGE).is_file():
        raise FileNotFoundError(f"Campus map not found: {ROOT / PAGE}")
    httpd, port = find_server()
    url = f"http://127.0.0.1:{port}/{PAGE}"
    print(f"WALL-E campus demo running at {url}")
    print("Controls: WASD / Arrow keys drive WALL-E, mouse drags camera, Ctrl+C stops server.")
    webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
