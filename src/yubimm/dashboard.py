"""Live browser dashboard for a paper-trading session (standard library only).

    PaperGateway --(observer, once per step)--> Dashboard.record()
    browser  --GET /state?p=N&f=M (every second)-->  new points + fills as JSON
    browser  --GET /--> dashboard.html (self-contained: no CDN, works offline)

The server binds to 127.0.0.1 only, so the page is never exposed to the network.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from yubimm.types import Side

PAGE = Path(__file__).with_name("dashboard.html")


class Dashboard:
    def __init__(self, meta: dict, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.meta = dict(meta, started=time.time(), finished=False)
        self.points: list[dict] = []
        self.fills: list[dict] = []
        self.status: dict = {}
        self._lock = threading.Lock()
        self._seen_fills = 0
        self._host, self._port = host, port
        self._server: ThreadingHTTPServer | None = None

    # -- data -------------------------------------------------------------------
    def record(self, gw, agent=None) -> None:
        """Observer hook: snapshot the gateway (and the agent's reasoning)."""
        s = gw.stats
        if s.last_mid is None:
            return
        tick, lot = gw.tick, gw.lot
        px = lambda t: float(t * tick) if t is not None else None  # noqa: E731
        my_bid = max((o.price for o in gw.orders.values() if o.side is Side.BUY), default=None)
        my_ask = min((o.price for o in gw.orders.values() if o.side is Side.SELL), default=None)
        now = time.time()
        point = {
            "t": now, "step": s.steps, "mid": float(s.last_mid),
            "bb": float(gw.raw_top[0]) if gw.raw_top[0] is not None else None,
            "ba": float(gw.raw_top[1]) if gw.raw_top[1] is not None else None,
            "mb": px(my_bid), "ma": px(my_ask),
            "pos": float(gw.position * lot), "pnl": float(gw.pnl(s.last_mid)),
        }
        new_fills = [{"t": now, "step": f.step, "px": float(f.price * tick), "qty": float(f.qty * lot),
                      "side": f.side_for(gw.name).value,
                      "liq": "maker" if f.maker_owner == gw.name else "taker"}
                     for f in gw.fill_log[self._seen_fills:]]
        self._seen_fills = len(gw.fill_log)
        d = getattr(agent, "last_debug", {}) or {}
        status = {
            "fills": s.fills, "bought": float(s.lots_bought * lot), "sold": float(s.lots_sold * lot),
            "feed_errors": s.feed_errors, "finished": gw.finished,
            "reduce_only": bool(d.get("reduce_only")), "shock": bool(d.get("shock")),
            "sigma": float(d["sigma"]) * float(tick) if "sigma" in d else None,
            "half_spread": float(d["half"]) * float(tick) if "half" in d else None,
            "tox_b": d.get("tox_b"), "tox_a": d.get("tox_a"),
            "mode_b": d.get("mode_b"), "mode_a": d.get("mode_a"),
            "bid_pulled": d.get("bid") is None and bool(d), "ask_pulled": d.get("ask") is None and bool(d),
        }
        with self._lock:
            last = self.points[-1] if self.points else None
            if last is None or last["step"] != point["step"]:
                self.points.append(point)
            else:                       # same step seen twice (recv end + send): keep latest
                self.points[-1] = point
            self.fills.extend(new_fills)
            self.status = status
            self.meta["finished"] = gw.finished

    def snapshot(self, since_points: int = 0, since_fills: int = 0) -> dict:
        with self._lock:
            return {"meta": self.meta, "status": self.status,
                    "points": self.points[since_points:], "fills": self.fills[since_fills:],
                    "n_points": len(self.points), "n_fills": len(self.fills)}

    # -- server -----------------------------------------------------------------
    def start(self) -> str:
        self._server, url = serve(PAGE, self.snapshot, self._host, self._port)
        return url

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def serve(page: Path, snapshot, host: str = "127.0.0.1", port: int = 8765):
    """Serve ``page`` at / and ``snapshot(p, f)`` as JSON at /state?p=&f= on a
    background thread. Returns (server, url); call server.shutdown() to stop."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                body, ctype = page.read_bytes(), "text/html; charset=utf-8"
            elif u.path == "/state":
                q = parse_qs(u.query)
                try:
                    p = max(0, int(q.get("p", ["0"])[0]))
                    f = max(0, int(q.get("f", ["0"])[0]))
                except ValueError:
                    self.send_error(400)
                    return
                body, ctype = json.dumps(snapshot(p, f)).encode(), "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # keep the terminal for the trading log
            pass

    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError:  # port busy: let the OS pick a free one
        server = ThreadingHTTPServer((host, 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://{host}:{server.server_address[1]}/"
