#!/usr/bin/env python3
"""
Serve the ROCm Learning Workbench with configuration from .env.

- Reads .env (ROCM_API_BASE_URL, ROCM_TUTOR_MODEL, ROCM_API_KEY, ROCM_SERVE_PORT)
- Injects the values into the page (window.ROCM_TUTOR) so the tutor chatbox
  is preconfigured without hardcoding credentials in the HTML
- Sends no-cache headers so edits to the deck always show after a refresh
- Binds 0.0.0.0 so the workbench is reachable on your LAN / tailnet

Usage:
    python3 serve.py [port]
"""
import http.server
import json
import socketserver
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "ROCm-Learning-Session.html"
MARKER = "<!--ROCM_TUTOR_CONFIG-->"


def load_env(path: Path) -> dict:
    env = {}
    if path.exists():
        for raw in path.read_text().splitlines():
            line = raw.strip().rstrip("\r")
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            env[key.strip()] = val.strip().strip('"').strip("'")
    return env


ENV = load_env(ROOT / ".env")


def tutor_config() -> dict:
    """Map .env keys to the page's config keys (must match DEF_CFG)."""
    return {
        "endpoint": ENV.get("ROCM_API_BASE_URL", ""),
        "model": ENV.get("ROCM_TUTOR_MODEL", ""),
        "key": ENV.get("ROCM_API_KEY", ""),
    }


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # No-cache: deck edits and config changes always show after refresh.
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html", "/ROCm-Learning-Session.html"):
            html = PAGE.read_text(encoding="utf-8")
            injected = json.dumps(tutor_config())
            snippet = "<script>window.ROCM_TUTOR = " + injected + ";</script>"
            html = html.replace(MARKER, snippet, 1)
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

    def log_message(self, fmt, *args):
        sys.stderr.write("[serve] " + (fmt % args) + "\n")


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(ENV.get("ROCM_SERVE_PORT", "8899"))
    tc = tutor_config()
    print("ROCm Learning Workbench")
    print(f"  ROCM_API_BASE_URL: {tc['endpoint'] or '(not set)'}")
    print(f"  ROCM_TUTOR_MODEL:  {tc['model'] or '(not set)'}")
    print(f"  ROCM_API_KEY:      {'(set)' if tc['key'] else '(empty — no auth)'}")
    with socketserver.ThreadingTCPServer(("0.0.0.0", port), Handler) as httpd:
        print(f"Serving on http://0.0.0.0:{port}/ROCm-Learning-Session.html")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
