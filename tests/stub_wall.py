#!/usr/bin/env python3
"""A stand-in for the Wall's API, for the kit's own tests. Standard library only, 127.0.0.1 only.

As a script: python3 stub_wall.py PORT_FILE POSTS_FILE
  It picks a free port, writes the port to PORT_FILE, and appends one JSON line per POST to POSTS_FILE:
  {"path": ..., "body": ...}. /api/join answers with a fixed id and token and the name it was given; a name that starts
  with "taken-" gets "-2" added, as the real Wall does for a name in use. Every other path answers {"ok": true}.
As a module: start(sink=None, status=200, delay=0, fail_first=0) returns (server, posts, url); posts is a list that fills as requests arrive.
  status answers every request with that HTTP status (500 for a broken Wall); delay waits that many seconds before
  answering (a stalled Wall). fail_first answers the first N requests with HTTP 500 and the rest normally (a blip). Each request has its own thread, so one stalled request does not hold up the next.
"""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = "stubtoken0123456789"


def make_handler(posts, sink=None, status=200, delay=0, fail_first=0):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("content-length") or 0))
            try:
                body = json.loads(raw)
            except ValueError:
                body = None
            entry = {"path": self.path, "body": body}
            posts.append(entry)
            code = 500 if len(posts) <= fail_first else status
            if sink:
                with open(sink, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry) + "\n")
            if self.path == "/api/join":
                name = str((body or {}).get("name", ""))
                reply = {"id": "stubrow", "token": TOKEN, "name": name + "-2" if name.startswith("taken-") else name}
            else:
                reply = {"ok": True}
            data = json.dumps(reply).encode()
            if delay:
                time.sleep(delay)
            try:
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass  # the caller gave up waiting

        def log_message(self, *args):
            pass

    return Handler


def start(sink=None, status=200, delay=0, fail_first=0):
    posts = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(posts, sink, status, delay, fail_first))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, posts, "http://127.0.0.1:%d" % server.server_address[1]


if __name__ == "__main__":
    server, _, _ = start(sys.argv[2])
    with open(sys.argv[1], "w", encoding="utf-8") as handle:
        handle.write(str(server.server_address[1]))
    threading.Event().wait()
