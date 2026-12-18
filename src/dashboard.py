"""Serve the booking dashboard from the local Python environment."""

import argparse
import json
import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from src import dashboard_results

WEB_DIR = Path(__file__).resolve().with_name("dashboard_web")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
}
MAX_BOOKING_BYTES = 16_384
LOG = logging.getLogger(__name__)


class DashboardHandler(BaseHTTPRequestHandler):
    def _send(self, status, content_type, payload):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, payload, status=HTTPStatus.OK):
        self._send(status, "application/json; charset=utf-8", json.dumps(payload, allow_nan=False).encode("utf-8"))

    def _error(self, status, message):
        self._json({"error": message}, status)

    def _local_host(self):
        port = self.server.server_address[1]
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def do_GET(self):
        if not self._local_host():
            self._error(HTTPStatus.FORBIDDEN, "Open the dashboard using its loopback URL.")
            return

        path = urlsplit(self.path).path
        try:
            self._get(path)
        except (OSError, ValueError, KeyError) as exc:
            LOG.error("Dashboard request failed at %s: %s", path, exc)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "The requested dashboard data could not be read.")

    def _get(self, path):
        if path in STATIC:
            filename, content_type = STATIC[path]
            self._send(HTTPStatus.OK, content_type, (WEB_DIR / filename).read_bytes())
        elif path == "/api/models":
            self._json(dashboard_results.load_comparisons())
        elif path == "/api/sample":
            from src.dashboard_inference import DEFAULT_BOOKING

            self._json(DEFAULT_BOOKING)
        elif path == "/api/diagrams":
            self._json([
                {
                    "title": diagram["title"],
                    "description": diagram["description"],
                    "url": "/figures/" + diagram["path"].name,
                }
                for diagram in dashboard_results.load_diagrams()
            ])
        elif path.startswith("/figures/"):
            for diagram in dashboard_results.load_diagrams():
                if path == "/figures/" + diagram["path"].name:
                    self._send(HTTPStatus.OK, "image/png", diagram["path"].read_bytes())
                    return
            self._error(HTTPStatus.NOT_FOUND, "Diagram not found.")
        else:
            self._error(HTTPStatus.NOT_FOUND, "Page not found.")

    def do_POST(self):
        if not self._local_host():
            self._error(HTTPStatus.FORBIDDEN, "Open the dashboard using its loopback URL.")
            return
        if self.path != "/api/predict":
            self._error(HTTPStatus.NOT_FOUND, "Page not found.")
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{self.headers['Host']}":
            self._error(HTTPStatus.FORBIDDEN, "Submit bookings from this dashboard.")
            return
        if self.headers.get_content_type() != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send a booking as JSON.")
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_BOOKING_BYTES:
            self._error(HTTPStatus.BAD_REQUEST, "Enter one booking with up to 16 KB of input.")
            return
        try:
            booking = json.loads(self.rfile.read(size))
        except (ValueError, RecursionError):
            self._error(HTTPStatus.BAD_REQUEST, "Enter valid JSON for one booking.")
            return

        from src.dashboard_inference import predict_booking

        try:
            predictions = predict_booking(booking)
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        try:
            self._json(predictions)
        except (TypeError, ValueError):
            LOG.exception("Prediction response could not be serialized")
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "The predictions could not be displayed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765, help="Local port (default: 8765)")
    parser.add_argument("--diagrams", action="store_true", help="Generate missing diagrams from H2 and exit")
    args = parser.parse_args()
    if args.diagrams:
        diagrams = dashboard_results.ensure_diagrams()
        print(f"{len(diagrams)} preprocessing diagrams available.")
        return
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler) as server:
            print(f"Booking dashboard: http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        parser.exit(1, f"Could not start the booking dashboard: {exc}\n")


if __name__ == "__main__":
    main()
