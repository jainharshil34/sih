"""Serve the built dashboard and an optional benchmark report on loopback."""

import argparse
import json
from pathlib import Path
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlsplit

DASHBOARD = Path(__file__).resolve().parent.parent / "dashboard" / "dist"


class DashboardHandler(SimpleHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(3)

    def _local(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            hosts.update(("127.0.0.1", "localhost"))
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{host}" for host in hosts})

    def list_directory(self, path):
        self.send_error(404)
        return None

    def do_HEAD(self):
        if not self._local():
            return self.send_error(403)
        return super().do_HEAD()

    def do_GET(self):
        if not self._local():
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == "/api/benchmark" and self.server.benchmark is not None:
            report = self.server.benchmark
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(report)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(report)
        elif path.startswith("/api/"):
            self.send_error(404)
        else:
            super().do_GET()


def make_server(port=8000, host="127.0.0.1", *, report=None):
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Dashboard requires a loopback address")
    if not (DASHBOARD / "index.html").is_file():
        raise ValueError("Dashboard build missing. Run npm ci and npm run build in dashboard first.")

    def handler(*args, **kwargs):
        return DashboardHandler(*args, directory=str(DASHBOARD), **kwargs)

    server = HTTPServer((host, port), handler)
    server.benchmark = json.dumps(report, allow_nan=False).encode("utf-8") if report is not None else None
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--report", type=Path, help="Explicitly publish a local metrics JSON to this dashboard")
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding="utf-8")) if args.report else None
        with make_server(args.port, args.host, report=report) as server:
            print(f"Dashboard available at http://{args.host}:{server.server_port}", flush=True)
            server.serve_forever()
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
