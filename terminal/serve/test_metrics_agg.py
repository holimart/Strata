"""serve/test_metrics_agg.py - the all-slot and per-tier metrics (serve/metrics_agg.py, prometheus.py, Service.metrics()).

    python -m unittest serve.test_metrics_agg -v
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import metrics_agg as ma  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.prometheus import Latencies, render  # noqa: E402
from serve.server import ByteTokenizer, ConvCacheLog, MockEngine, Service  # noqa: E402
from serve.test_prometheus import parse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# lines exactly as the engine writes them (generate.cpp)
PARKED = ("strata serve: conversation cache: parked 24500 tokens in 310.2 ms; parked=3 bytes=2147483648 evictions=1 "
          "snapshot_bytes=1087000000 reused_kv_bytes=0")
PARKED_SLOT = ("strata serve: conversation cache: parked 9000 tokens from slot 2 in 80.0 ms; parked=4 bytes=3000000000 "
               "evictions=1 snapshot_bytes=400000000 reused_kv_bytes=0")
RESTORED_RAM = ("strata serve: conversation cache: restored 24400 tokens (live) in 130.5 ms; parked=2 bytes=1000000000; "
                "tier=ram restored_bytes=1087000000")
RESTORED_SSD = ("strata serve: conversation cache: restored 114000 tokens (checkpoint) in 490.0 ms; parked=2 bytes=1000000000; "
                "tier=ssd restored_bytes=2400000000")
READ_BACK = ("strata serve: conversation cache: read 114000 tokens back from the SSD tier in 3600.0 ms (this prompt starts with "
             "113859 of them); on SSD 7, 9000 MiB")
SPILLED = ("strata serve: conversation cache: spilled 22000 tokens to the SSD tier (evicted from RAM, written in the background) in "
           "900.0 ms; on SSD 8, 10000 MiB")
GAVE_BACK = "strata batch: slot 3 gave back 24000 tokens of this conversation (all it holds) in 2.5 ms"
TIERS = ("strata serve: conversation cache: tiers ram_entries=3 ram_bytes=2147483648 ram_cap_bytes=6442450944 ram_slots=16 "
         "ram_evictions=9 ram_evict_spilled=7 ram_evict_dropped=2 ssd_on=1 ssd_entries=8 ssd_bytes=10485760000 "
         "ssd_cap_bytes=85899345920 ssd_puts=11 ssd_put_bytes=12000000000 ssd_put_failed=1 ssd_takes=4 ssd_take_bytes=7000000000 "
         "ssd_take_failed=0 ssd_drop_cap=3 ssd_drop_entries=1 ssd_drop_ttl=2 ssd_drop_superseded=5 ssd_drop_unreadable=0 "
         "ssd_drop_reclaimed=1 ssd_drop_cleared=0 ssd_lost_bytes=9000000000")


class Helpers(unittest.TestCase):
    def test_timestamp_in_front_and_out_again(self):
        line = ma.log_timestamp(1_800_000_000.123) + "strata serve: x"
        self.assertRegex(line, r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.123\] strata serve: x$")
        self.assertEqual(ma.strip_log_timestamp(line), "strata serve: x")
        self.assertEqual(ma.strip_log_timestamp("strata serve: x"), "strata serve: x")
        self.assertEqual(ma.LOG_TS_ML.sub("", line + "\n" + line), "strata serve: x\nstrata serve: x")

    def test_timestamps_are_an_option(self):
        self.assertFalse(ma.timestamps_wanted({}))
        self.assertTrue(ma.timestamps_wanted({"STRATA_ENGINE_LOG_TIMESTAMPS": "1"}))
        self.assertFalse(ma.timestamps_wanted({"STRATA_ENGINE_LOG_TIMESTAMPS": "0"}))

    def test_pump_copies_every_line_with_a_time(self):
        src, dst = io.StringIO("a\nb\n"), io.StringIO()
        ma.pump_stderr(src, dst, clock=lambda: 1_800_000_000.0)
        lines = dst.getvalue().splitlines()
        self.assertEqual([ma.strip_log_timestamp(x) for x in lines], ["a", "b"])
        self.assertTrue(all(ma.LOG_TS.match(x) for x in lines))

    def test_slot_rate_is_recent_not_lifetime(self):
        live = {"first_token": 100.0, "generated": 0}
        for i in range(0, 41):                      # 40 s at 10 tok/s ...
            live["generated"] = i * 10
            ma.note_tokens(live, live["generated"], 100.0 + i)
        live["generated"] = 400                     # ... then a 10 s stall
        now = 150.0
        self.assertEqual(ma.window_rate(live, now, 10.0), 0.0)         # recent: nothing flows
        mean = live["generated"] / (now - live["first_token"])
        self.assertGreater(mean, 7)                                   # the lifetime mean would still say ~8
        live["generated"] = 500                                       # it runs again: 100 tokens in the window
        self.assertAlmostEqual(ma.window_rate(live, now, 10.0), 10.0, places=1)

    def test_slot_rate_before_the_window_is_full_and_before_a_token(self):
        self.assertIsNone(ma.window_rate({"first_token": None, "generated": 0}, 5.0))
        live = {"first_token": 100.0, "generated": 30}
        self.assertAlmostEqual(ma.window_rate(live, 103.0, 10.0), 10.0)      # since the first token

    def test_rate_window_counts_a_fixed_window_and_nothing_else(self):
        w = ma.RateWindow(window=10.0)
        self.assertIsNone(w.rate(0))
        for t in range(0, 31):                       # 5 tok/s for 20 s, then 50 tok/s for 10 s
            w.sample(5 * t if t <= 20 else 100 + 50 * (t - 20), now=float(t))
        self.assertAlmostEqual(w.rate(30.0), 50.0)

    def test_union_is_not_the_sum(self):
        u = ma.IntervalUnion()
        for k in range(8):                           # 8 parallel requests of 10 s each over the same 10 s
            u.add(100.0, 110.0)
        self.assertAlmostEqual(u.total(200.0), 10.0)           # wall clock 10 s, the sum would be 80 s
        u.add(105.0, 125.0)
        self.assertAlmostEqual(u.total(200.0), 25.0)
        u.add(300.0, 301.0)
        self.assertAlmostEqual(u.total(400.0), 26.0)
        self.assertAlmostEqual(u.total(400.0, open_intervals=[(399.0, None)]), 27.0)            # still running: up to now
        self.assertAlmostEqual(u.total(400.0, open_intervals=[(300.5, None)]), 125.0)

    def test_union_folds_old_intervals_without_changing_the_total(self):
        u = ma.IntervalUnion(horizon=100.0)
        for k in range(50):
            u.add(k * 10.0, k * 10.0 + 5.0)
        self.assertAlmostEqual(u.total(600.0), 250.0)
        self.assertLess(len(u.iv), 50)

    def test_slots_per_state_and_the_kv_they_hold(self):
        slots = [{"slot": 0, "state": "decoding", "prompt_tokens": 1000, "generated": 50, "tok_s": 8.0},
                 {"slot": 1, "state": "decoding", "prompt_tokens": 2000, "generated": 10, "tok_s": 7.5},
                 {"slot": 2, "state": "reading", "prompt_tokens": 5000, "prompt_read": 1000, "generated": 0},
                 {"slot": 3, "state": "idle", "held_tokens": 300},
                 {"slot": 4, "state": "idle", "held_tokens": 0}]
        self.assertEqual(ma.slot_states(slots), {"idle": 1, "reading": 1, "decoding": 2, "parked": 1})
        a = ma.aggregate(slots, 10000)
        self.assertEqual(a["kv_tokens_held"], 1050 + 2010 + 5000 + 300)
        self.assertEqual(a["kv_tokens_capacity"], 50000)
        self.assertAlmostEqual(a["kv_usage_perc"], 8360 / 50000, places=4)
        self.assertEqual(a["decode_tok_s_slots"], 15.5)
        self.assertEqual(a["reading_prompt_tokens"], 4000)
        self.assertEqual(ma.aggregate_state(a["slots"]), "decoding")
        self.assertEqual(ma.aggregate_state({"reading": 1}), "reading")
        self.assertEqual(ma.aggregate_state({}, loaded=False), "unloaded")

    def test_cold_miss_needs_a_big_prompt_read_mostly_from_scratch(self):
        self.assertTrue(ma.cold_miss(100000, 0))
        self.assertTrue(ma.cold_miss(100000, 19000))
        self.assertFalse(ma.cold_miss(100000, 21000))
        self.assertFalse(ma.cold_miss(2000, 0))                      # small: re-reading it is cheap
        self.assertFalse(ma.cold_miss(0, 0))
        self.assertEqual(ma.cold_thresholds({"STRATA_COLD_MISS_MIN_TOKENS": "5000", "STRATA_COLD_MISS_MAX_REUSED_PCT": "50"}), (5000, 0.5))


class Tiers(unittest.TestCase):
    def feed(self, *lines):
        t = ma.TierCounters()
        for x in lines:
            t.feed(x)
        return t, t.snapshot()

    def test_ram_park_and_restore(self):
        t, s = self.feed(PARKED, PARKED_SLOT, RESTORED_RAM)
        self.assertEqual(s["parks"]["ram"], 2)
        self.assertEqual(s["bytes_written"]["ram"], 1087000000 + 400000000)
        self.assertEqual(s["restores"]["ram"], 1)
        self.assertEqual(s["bytes_read"]["ram"], 1087000000)
        self.assertEqual(s["evicted"]["slot"]["spilled"], 1)          # the slot's conversation went to the RAM tier
        counts, total, n = s["restore_seconds"]["ram"]
        self.assertEqual(n, 1)
        self.assertAlmostEqual(total, 0.1305, places=4)
        self.assertEqual(s["resident"]["ram"]["entries"], 2)

    def test_nvme_restore_is_the_read_plus_the_copy(self):
        t, s = self.feed(READ_BACK, RESTORED_SSD)
        self.assertEqual(s["restores"]["nvme"], 1)
        self.assertEqual(s["restores"]["ram"], 0)
        self.assertAlmostEqual(s["restore_seconds"]["nvme"][1], 3.6 + 0.49, places=3)
        self.assertEqual(s["bytes_read"]["nvme"], 2400000000)
        self.assertEqual(s["resident"]["nvme"]["entries"], 7)
        self.assertEqual(s["resident"]["nvme"]["bytes"], 9000 << 20)
        # the next RAM restore must not inherit the read-back time
        t.feed(RESTORED_RAM)
        self.assertAlmostEqual(t.snapshot()["restore_seconds"]["ram"][1], 0.1305, places=4)

    def test_an_older_engine_without_the_tier_suffix_is_told_by_its_read_back_line(self):
        old = RESTORED_SSD.split("; tier=")[0]
        t, s = self.feed(READ_BACK, old)
        self.assertEqual(s["restores"]["nvme"], 1)

    def test_slot_hit_and_overwrite_without_park(self):
        t, s = self.feed(GAVE_BACK, "strata serve: conversation cache: slot 5 not parked before its overwrite (device sync failed)",
                         "strata serve: conversation cache: allocation failed; skip parking slot 1")
        self.assertEqual(s["restores"]["slot"], 1)
        self.assertEqual(s["evicted"]["slot"]["dropped"], 2)
        self.assertEqual(s["dropped"]["slot"]["not_parked_before_overwrite"], 1)

    def test_spill_and_the_engines_own_counters(self):
        t, s = self.feed(SPILLED)
        self.assertEqual(s["parks"]["nvme"], 1)
        self.assertFalse(s["engine_counters"])
        t.feed(TIERS)
        s = t.snapshot()
        self.assertTrue(s["engine_counters"])
        self.assertEqual(s["bytes_written"]["nvme"], 12000000000)
        self.assertEqual(s["bytes_read"]["nvme"], 7000000000)
        self.assertEqual(s["parks"]["nvme"], 11)
        self.assertEqual(s["evicted"]["ram"], {"spilled": 7, "dropped": 2})
        d = s["dropped"]["nvme"]
        self.assertEqual((d["cap"], d["entries"], d["ttl"], d["superseded"], d["reclaimed"]), (3, 1, 2, 5, 1))
        self.assertEqual(d["write_failed"], 1)
        r = s["resident"]
        self.assertEqual((r["nvme"]["entries"], r["nvme"]["bytes"], r["nvme"]["capacity_bytes"]), (8, 10485760000, 85899345920))
        self.assertEqual((r["ram"]["entries"], r["ram"]["capacity_bytes"]), (3, 6442450944))

    def test_losses_the_engine_logs_in_words(self):
        t, s = self.feed("strata serve: conversation cache: could not read 5000 tokens back from the SSD tier (not enough RAM to read it); the prompt is read again",
                         "strata serve: conversation cache: not spilling 800 tokens (evicted from RAM): reading them again (about 300 ms here) costs less than the SSD round trip of 20 MiB (about 900 ms)",
                         "strata serve: conversation cache: dropped 2 superseded copies of this conversation; parked=1")
        self.assertEqual(s["dropped"]["nvme"]["read_failed"], 1)
        self.assertEqual(s["dropped"]["ram"]["not_worth_spilling"], 1)
        self.assertEqual(s["dropped"]["ram"]["superseded"], 2)

    def test_other_lines_are_not_cache_lines(self):
        t = ma.TierCounters()
        self.assertFalse(t.feed("strata serve: prompt 100 tokens = 10 reused + 90 read in 50 ms"))

    def test_merge_adds_the_slot_tier_and_cold_counters(self):
        _, s = self.feed(GAVE_BACK)
        slots = [{"state": "idle", "held_tokens": 500}, {"state": "idle", "held_tokens": 0}, {"state": "decoding"}]
        v = ma.merge_cache_view(s, slots, 1000, {}, {"cold_misses": 4}, slot_parks=9)
        self.assertEqual(v["parks"]["slot"], 9)
        self.assertEqual(v["resident"]["slot"]["entries"], 1)
        self.assertEqual(v["resident"]["slot"]["tokens"], 500)
        self.assertEqual(v["resident"]["slot"]["capacity_entries"], 3)
        self.assertEqual(v["cold"]["cold_misses"], 4)


class LogReader(unittest.TestCase):
    def test_conv_cache_log_reads_stamped_lines_and_keeps_the_tiers(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "engine.log")
            lines = [PARKED, READ_BACK, RESTORED_SSD, GAVE_BACK, TIERS,
                     "strata serve: after non-finite logits (#879): the restored session replaces the live one; dropped 3 parked conversations"]
            with open(path, "w") as f:
                for i, x in enumerate(lines):
                    f.write(ma.log_timestamp(1_800_000_000.0 + i) + x + "\n")
            log = ConvCacheLog()
            st = log.poll(path, 0)
            self.assertEqual((st["parks"], st["restores"]), (1, 1))
            self.assertEqual(st["parked"], 0)                               # the stamped clear line still matches
            tiers = st["tiers"]
            self.assertEqual(tiers["restores"], {"slot": 1, "ram": 0, "nvme": 1})
            self.assertEqual(tiers["bytes_written"]["nvme"], 12000000000)


class Fake(MockEngine):
    batch, waiting = 8, 0
    slot_parks = 4

    def slots_view(self):
        # one slot still reads a big prompt (the NEWEST request) while two decode and one holds a conversation
        return [{"slot": 0, "state": "decoding", "prompt_tokens": 1000, "prompt_read": None, "generated": 100, "elapsed_s": 30.0,
                 "tok_s": 7.5, "tok_s_mean": 3.3},
                {"slot": 1, "state": "decoding", "prompt_tokens": 2000, "prompt_read": None, "generated": 40, "elapsed_s": 20.0,
                 "tok_s": 8.5, "tok_s_mean": 2.0},
                {"slot": 2, "state": "reading", "prompt_tokens": 90000, "prompt_read": 20000, "generated": 0, "elapsed_s": 12.0,
                 "tok_s": None},
                {"slot": 3, "state": "idle", "held_tokens": 7000}] + [{"slot": i, "state": "idle", "held_tokens": 0} for i in range(4, 8)]


class ServiceView(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(Fake(tok, "</think>\n\nhello", max_context=262144), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        now = time.time()
        # the newest request is the one still reading its prompt
        self.st = {"busy": True, "phase": "reading the prompt", "prompt_tokens": 90000, "generated": 0, "started": now - 12,
                   "first_token": None, "max_tokens": 100}
        self.st2 = {"busy": True, "phase": "answering", "prompt_tokens": 1000, "generated": 100, "started": now - 30,
                    "first_token": now - 29, "max_tokens": 100}
        self.svc.live_reqs[id(self.st2)] = (self.st2, [])
        self.svc.live_reqs[id(self.st)] = (self.st, [])

    def test_state_and_rates_are_over_all_slots_not_the_newest_request(self):
        m = self.svc.metrics()
        live = m["live"]
        self.assertEqual(live["newest_request"]["state"], "reading")        # what the old fields describe
        self.assertEqual(live["state"], "generating")                       # what the engine does: two slots decode
        self.assertEqual(live["agg"]["slots"], {"idle": 4, "reading": 1, "decoding": 2, "parked": 1})
        self.assertIsNotNone(live["tok_s"])                                 # the answer speed is not hidden
        self.assertEqual(live["agg"]["decode_tok_s_slots"], 16.0)
        self.assertEqual(live["agg"]["kv_tokens_held"], 1100 + 2040 + 90000 + 7000)
        self.assertEqual(live["agg"]["kv_tokens_capacity"], 8 * 262144)
        self.assertIsNone(live["prefill_tok_s_mean"] if not live["agg"]["slots"]["reading"] else None)
        self.assertEqual(m["cache_tiers"]["parks"]["slot"], 4)
        self.assertEqual(m["cache_tiers"]["resident"]["slot"]["tokens"], 7000)

    def test_prometheus_counts_decoding_slots_and_exports_the_new_names(self):
        got = parse(render(self.svc.metrics(), self.svc.latencies.snapshot()))
        lab = 'model_name="%s"' % self.svc.model
        for state, n in (("decoding", 2), ("reading", 1), ("parked", 1), ("idle", 4)):
            self.assertEqual(got[("strata:live_slots", lab + f',state="{state}"')], n, state)
        self.assertNotIn(("strata:live_slots", lab + ',state="generating"'), got)       # the label that never matched
        self.assertEqual(got[("strata:live_state", lab + ',state="generating"')], 1)
        self.assertEqual(got[("strata:newest_request_state", lab + ',state="reading"')], 1)
        self.assertEqual(got[("strata:slot_tok_s", lab + ',slot="1"')], 8.5)
        self.assertNotIn(("strata:slot_tok_s", lab + ',slot="2"'), got)               # reading: no rate yet
        self.assertEqual(got[("strata:slot_tokens_held", lab + ',slot="3"')], 7000)
        self.assertEqual(got[("strata:kv_tokens_held", lab)], 100140)
        self.assertAlmostEqual(got[("vllm:kv_cache_usage_perc", lab)], 100140 / (8 * 262144), places=4)
        self.assertEqual(got[("strata:cache_parks_total", lab + ',tier="slot"')], 4)
        self.assertEqual(got[("strata:cache_resident_tokens", lab + ',tier="slot"')], 7000)
        self.assertEqual(got[("strata:cache_capacity_entries", lab + ',tier="slot"')], 8)
        for tier in ("slot", "ram", "nvme"):
            self.assertIn(("strata:cache_restore_seconds_count", lab + f',tier="{tier}"'), got)

    def test_decode_speed_has_a_window_and_a_lifetime_label(self):
        now = time.time()
        self.svc.decode_rate.sample(0, now - 12)
        self.svc.decode_rate.sample(300, now - 2)           # 30 tok/s over the window
        self.svc.busy["decode"].add(now - 100, now - 50)     # 50 s of wall-clock decoding
        with self.svc.status_lock:
            self.svc.totals["output_tokens"] = 1000
        live = self.svc.metrics()["live"]["agg"]
        self.assertEqual(live["decode_tok_s_window_s"], 10.0)
        got = parse(render(self.svc.metrics(), self.svc.latencies.snapshot()))
        lab = 'model_name="%s"' % self.svc.model
        self.assertIn(("strata:decode_tok_s", lab + ',window="10s"'), got)
        self.assertIn(("strata:decode_tok_s", lab + ',window="lifetime"'), got)
        self.assertGreater(got[("strata:decode_tok_s", lab + ',window="lifetime"')], 0)

    def test_busy_time_is_wall_clock_next_to_the_summed_time(self):
        now = time.time()
        for _ in range(8):                          # eight requests, all running the same 10 s
            self.svc._note_finished(now - 20, now - 15, now - 10, 5000, 4900)
        with self.svc.status_lock:
            self.svc.totals["prompt_ms"] += 8 * 5000.0
            self.svc.totals["decode_ms"] += 8 * 5000.0
        self.svc.live_reqs.clear()
        b = self.svc.metrics()["busy"]
        self.assertAlmostEqual(b["request_busy_s"], 10.0, places=2)
        self.assertAlmostEqual(b["decode_busy_s"], 5.0, places=2)
        self.assertAlmostEqual(b["prompt_busy_s"], 5.0, places=2)
        self.assertEqual(b["decode_summed_s"], 40.0)                         # what totals_decode_seconds_total says
        got = parse(render(self.svc.metrics(), self.svc.latencies.snapshot()))
        lab = 'model_name="%s"' % self.svc.model
        self.assertAlmostEqual(got[("strata:busy_seconds_total", lab + ',kind="decode"')], 5.0, places=2)
        self.assertEqual(got[("strata:totals_decode_seconds_total", lab)], 40.0)

    def test_cold_misses_are_counted_on_big_prompts_read_from_scratch(self):
        now = time.time()
        self.svc._note_finished(now - 100, now - 50, now, 120000, 0)           # cold
        self.svc._note_finished(now - 100, now - 99, now, 120000, 118000)       # warm
        self.svc._note_finished(now - 100, now - 99, now, 500, 0)               # small
        c = self.svc.metrics()["cache_tiers"]["cold"]
        self.assertEqual((c["requests"], c["big_requests"], c["cold_misses"], c["cold_read_tokens"], c["reused_requests"]),
                         (3, 2, 1, 120000, 1))
        got = parse(render(self.svc.metrics(), self.svc.latencies.snapshot()))
        lab = 'model_name="%s"' % self.svc.model
        self.assertEqual(got[("strata:cache_cold_misses_total", lab)], 1)
        self.assertEqual(got[("strata:cache_cold_miss_read_tokens_total", lab)], 120000)


class Render(unittest.TestCase):
    def test_all_tiers_and_outcomes_render_from_a_snapshot(self):
        t = ma.TierCounters()
        for x in (PARKED, READ_BACK, RESTORED_SSD, GAVE_BACK, SPILLED, TIERS):
            t.feed(x)
        view = ma.merge_cache_view(t.snapshot(), [{"state": "idle", "held_tokens": 10}], 1000, {}, {"cold_misses": 2, "min_tokens": 8192,
                                                                                                    "max_reused_pct": 20.0}, slot_parks=3)
        got = parse(render({"engine": {"model": "m"}, "live": {}, "totals": {}, "cache_tiers": view}, Latencies().snapshot()))
        lab = 'model_name="m"'
        self.assertEqual(got[("strata:cache_evictions_total", lab + ',tier="ram",outcome="spilled"')], 7)
        self.assertEqual(got[("strata:cache_evictions_total", lab + ',tier="ram",outcome="dropped"')], 2)
        self.assertEqual(got[("strata:cache_dropped_total", lab + ',tier="nvme",reason="cap"')], 3)
        self.assertEqual(got[("strata:cache_dropped_total", lab + ',tier="nvme",reason="ttl"')], 2)
        self.assertEqual(got[("strata:cache_bytes_written_total", lab + ',tier="nvme"')], 12000000000)
        self.assertEqual(got[("strata:cache_resident_bytes", lab + ',tier="nvme"')], 10485760000)
        self.assertEqual(got[("strata:cache_capacity_bytes", lab + ',tier="nvme"')], 85899345920)
        self.assertEqual(got[("strata:cache_restores_total", lab + ',tier="nvme"')], 1)
        self.assertEqual(got[("strata:cache_restore_seconds_count", lab + ',tier="nvme"')], 1)
        self.assertEqual(got[("strata:cache_cold_min_tokens", lab)], 8192)
        self.assertNotIn(("strata:cache_bytes_written_total", lab + ',tier="slot"'), got)      # a slot writes no bytes

    def test_an_older_server_record_without_the_new_keys_still_renders(self):
        parse(render({"engine": {"model": "m"}, "live": {"state": "idle", "slots": [{"state": "idle"}]}, "totals": {}}, Latencies().snapshot()))


if __name__ == "__main__":
    unittest.main()
