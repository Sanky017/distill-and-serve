"""Thin stdlib HTTP transport for :class:`~distill_serve.serving.gateway.Gateway`.

Deliberately dependency-free: ``ThreadingHTTPServer`` with HTTP/1.1 keep-alive, bounded body
sizes, and a single dispatch call into the transport-agnostic gateway. That keeps the Docker
image small and means the whole product runs on a bare Python install with no FastAPI/uvicorn.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from distill_serve.serving.gateway import (
    MAX_BODY_BYTES,
    Gateway,
    GatewayConfig,
    GatewayResponse,
    parse_query,
)
from distill_serve.serving.service import TriageInferenceService


def make_gateway_handler(gateway: Gateway) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to a :class:`Gateway` instance."""

    class GatewayHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "DistillServe/0.2"
        sys_version = ""

        def _headers_dict(self) -> dict[str, str]:
            return {k.lower(): v for k, v in self.headers.items()}

        def _write(self, response: GatewayResponse) -> None:
            self.send_response(response.status)
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(response.body)))
            for key, value in response.headers.items():
                self.send_header(key, value)
            self.end_headers()
            if response.body:
                self.wfile.write(response.body)

        def _dispatch(self, method: str) -> None:
            path, query = parse_query(self.path)
            declared = int(self.headers.get("Content-Length") or 0)
            if declared > MAX_BODY_BYTES:
                self._write(
                    GatewayResponse.json(
                        413,
                        {
                            "error": {
                                "code": "payload_too_large",
                                "message": f"Body exceeds {MAX_BODY_BYTES} bytes",
                                "request_id": None,
                            }
                        },
                    )
                )
                return
            body = self.rfile.read(declared) if declared else b""
            response = gateway.handle(
                method=method,
                path=path,
                query=query,
                headers=self._headers_dict(),
                body=body,
                client_ip=self.client_address[0] if self.client_address else "unknown",
            )
            self._write(response)

        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._dispatch("OPTIONS")

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            """Silence stdlib per-request logging; the gateway emits structured JSON logs."""
            return

    return GatewayHandler


class GatewayHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server tuned for concurrent inference traffic.

    The stdlib default ``request_queue_size`` is 5, which drops connections (RST) as soon as a
    handful of clients connect simultaneously - unacceptable for a gateway. ``daemon_threads``
    lets the process exit cleanly on SIGTERM without waiting for keep-alive sockets.
    """

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    service: TriageInferenceService | None = None,
    gateway: Gateway | None = None,
    config: GatewayConfig | None = None,
) -> ThreadingHTTPServer:
    """Instantiate a ``ThreadingHTTPServer`` serving the gateway on ``host:port``."""
    if gateway is None:
        db = getattr(service, "db", None)
        gateway = Gateway(service=service, config=config, db=db)
    handler_cls = make_gateway_handler(gateway)
    server = GatewayHTTPServer((host, port), handler_cls)
    server.gateway = gateway  # type: ignore[attr-defined]  # handy for tests/ops introspection
    return server
