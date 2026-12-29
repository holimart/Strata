"""The monitor shows what all slots and all cache tiers do, and the gateway's queue next to Pre-admit."""
from __future__ import annotations

import json
import threading
import time
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from strata_cli.client import Endpoint, fetch_gateway, normalize_legacy, sanitize_telemetry
from strata_cli.dashboard import MonitorHistory, render_dashboard
from strata_cli.render import cache_lines, gateway_text, render_view, slot_text
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service
from serve.test_metrics_agg import Fake, PARKED, RESTORED_SSD, READ_BACK, GAVE_BACK, TIERS, ROOT
from serve import metrics_agg as ma


class Gw(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path != "/router" or self.headers.get("Authorization") != "Bearer gk":
            self.send_response(401)
            self.end_headers()
            return
        body = json.dumps({"local": {"inflight": 14, "queued": 6, "max_inflight": 8, "queue_timeouts": 2, "admitted": 40,
                                      "waited": 12, "wait_max_s": 71.5, "wait_mean_s": 9.0},
                           "hold": {"active": False}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def snapshot():
    tok = ByteTokenizer()
    svc = Service(Fake(tok, "</think>\n\nhi", max_context=262144), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
    now = time.time()
    st = {"busy": True, "phase": "reading the prompt", "prompt_tokens": 90000, "generated": 0, "started": now - 12,
          "first_token": None, "max_tokens": 100}
    svc.live_reqs[id(st)] = (st, [])
    t = ma.TierCounters()
    for x in (PARKED, READ_BACK, RESTORED_SSD, GAVE_BACK, TIERS):
        t.feed(x)
    svc.conv_log.tiers = t                      # (what the engine log would have said)
    svc.conv_log.key = ("x", 0)
    metrics = svc.metrics()
    metrics["cache_tiers"] = ma.merge_cache_view(t.snapshot(), Fake(tok, "").slots_view(), 262144, {}, {"cold_misses": 3, "big_requests": 40,
                                                  "min_tokens": 8192, "max_reused_pct": 20.0, "cold_read_tokens": 300000}, 4)
    return sanitize_telemetry(normalize_legacy(metrics, svc.v1_status()))


class Monitor(unittest.TestCase):
    def test_slots_per_state_and_aggregate_rates_survive_the_snapshot(self):
        s = snapshot()
        w = s["work"]
        self.assertEqual((w["decoding_slots"], w["reading_slots"], w["parked_slots"], w["idle_slots"]), (2, 1, 1, 4))
        self.assertEqual(w["kv_tokens_capacity"], 8 * 262144)
        self.assertIn("decoding 2  reading 1  parked 1  idle 4", slot_text(w))
        self.assertIsNotNone(s["rates"]["answer_tok_s"])             # not hidden although the newest request still reads

    def test_cache_tiers_are_in_the_snapshot_and_the_views(self):
        s = snapshot()
        c = s["cache"]
        self.assertEqual(c["restores"]["nvme"], 1)
        self.assertEqual(c["dropped"]["nvme"]["cap"], 3)
        self.assertEqual(c["evicted"]["ram"]["dropped"], 2)
        self.assertEqual(c["cold"]["cold_misses"], 3)
        text = "\n".join(cache_lines(s, 100))
        self.assertIn("NVMe", text)
        self.assertIn("cold misses 3 of 40 big requests", text)
        view = render_view(s, "overview", width=120, height=60)
        self.assertIn("Conversation cache", view)
        self.assertIn("Slots decoding 2", view)
        self.assertIn("all slots", view)

    def test_a_snapshot_from_an_older_server_has_no_cache_lines(self):
        s = sanitize_telemetry({"schema_version": 1, "source": "server-v1", "work": {}, "rates": {}})
        self.assertEqual(cache_lines(s, 100), [])
        self.assertEqual(slot_text(s["work"]), "")
        self.assertEqual(gateway_text(s), "")

    def test_gateway_queue_next_to_pre_admit(self):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Gw)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            gw = fetch_gateway(url, "gk")
            self.assertEqual((gw["queued"], gw["inflight"], gw["engine_inflight"], gw["max_inflight"]), (6, 14, 8, 8))
            self.assertEqual(gw["wait_max_s"], 71.5)
            self.assertIn("error", fetch_gateway(url, "wrong"))                     # a refused key says so, not zeros
            s = snapshot()
            s["gateway"] = gw
            self.assertIn("Gateway queue 6 (in flight 14, engine 8/8)", gateway_text(s))
            self.assertIn("Pre-admit", render_view(s, "overview", width=140, height=60))
            self.assertIn("Gateway queue 6", render_view(s, "overview", width=140, height=60))
            from rich.console import Console
            import io
            out = io.StringIO()
            Console(file=out, width=110, color_system=None).print(render_dashboard(
                s, width=110, height=45, history=MonitorHistory(), color=False))
            self.assertIn("Gateway queue 6", out.getvalue())
            self.assertIn("CONVERSATION CACHE", out.getvalue())
            self.assertIn("decoding 2", out.getvalue())
        finally:
            httpd.shutdown()

    def test_the_endpoint_adds_the_gateway_to_every_snapshot(self):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Gw)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            ep = Endpoint("http://127.0.0.1:9", None, 1.0, "", url, "gk")
            with unittest.mock.patch.object(Endpoint, "_server_snapshot", lambda self: {"work": {}}):
                self.assertEqual(ep.snapshot()["gateway"]["queued"], 6)
            with unittest.mock.patch.object(Endpoint, "_server_snapshot", lambda self: {"work": {}}):
                self.assertNotIn("gateway", Endpoint("http://127.0.0.1:9", None, 1.0).snapshot())
        finally:
            httpd.shutdown()

    def test_unreachable_gateway_is_said(self):
        self.assertIn("error", fetch_gateway("http://127.0.0.1:9", None, 0.5))
        self.assertIn("unreachable", gateway_text({"gateway": {"error": "gateway unreachable (URLError)"}}))


if __name__ == "__main__":
    import unittest.mock  # noqa: F401
    unittest.main()
