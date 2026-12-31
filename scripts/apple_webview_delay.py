"""Compare two WebKit requests to one slow loopback fixture without running any model."""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WAIT_SECONDS = 75


class SlowPreview(BaseHTTPRequestHandler):
    def respond(self, payload: bytes) -> None:
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "tauri://localhost")
        self.send_header("Access-Control-Allow-Methods", "POST")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self) -> None:
        self.respond(b"")

    def do_POST(self) -> None:
        if self.path != "/edit/preview" or self.rfile.read(int(self.headers["Content-Length"])) != b"{}":
            self.send_error(400)
            return
        time.sleep(WAIT_SECONDS)
        try:
            self.respond(b'{"ok":true}')
        except (ConnectionResetError, BrokenPipeError):
            # The control fetch may already have disconnected.
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", 0), SlowPreview) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            request = {"port": httpd.server_port, "route": "/edit/preview", "payload": {}, "compareIdle": True}
            process = subprocess.run(
                [args.probe], input=json.dumps(request), text=True, stdout=subprocess.PIPE, check=True, timeout=180,
            )
        finally:
            httpd.shutdown()
            thread.join()
    result = json.loads(process.stdout)
    result["delay_seconds"] = WAIT_SECONDS
    print(result)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    # Do not require the old request to fail on a future WebKit release.
    if not result["candidate"]["completed"] or result["candidate"]["milliseconds"] < WAIT_SECONDS * 1000:
        raise ValueError("WebKit did not receive the slow preview result")


if __name__ == "__main__":
    main()
