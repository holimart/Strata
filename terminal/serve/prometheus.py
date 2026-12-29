"""GET /metrics in the Prometheus text format, with vLLM's metric names, so the dashboards and alerts written for a
vLLM server read a Strata server unchanged.  Everything comes from the server's own record (Service.metrics(), the
same dict the JSON /metrics returns) plus three latency histograms observed when a request finishes.

What vLLM has no name for is the JSON's own facts under `strata:`, named after the JSON's keys (live.tok_s ->
strata:live_tok_s, totals.decode_ms -> strata:totals_decode_seconds_total, hardware.gpu_util -> strata:gpu_util), so
the two formats say the same thing and a panel can be moved from the Monitor tab to Grafana by its key."""
import threading

# vLLM's buckets for the request latencies (seconds)
BUCKETS = (0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0,
           80.0, 160.0, 640.0, 2560.0)
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def wants_prometheus(accept: str, query: str) -> bool:
    """Prometheus asks with Accept: text/plain or application/openmetrics-text; a person can add ?format=prometheus.
    Anything else (the Monitor tab, curl without a header) keeps the JSON."""
    return "format=prometheus" in (query or "") or "openmetrics" in (accept or "") or "text/plain" in (accept or "")


class Histogram:
    def __init__(self):
        self.counts = [0] * len(BUCKETS)
        self.sum = 0.0
        self.n = 0

    def observe(self, v: float, times: int = 1):
        if v is None or times <= 0:
            return
        for i, b in enumerate(BUCKETS):
            if v <= b:
                self.counts[i] += times
        self.sum += v * times
        self.n += times


class Latencies:
    """Time to first token, the time between tokens and the whole request, per finished request."""

    def __init__(self):
        self.lock = threading.Lock()
        self.ttft, self.itl, self.e2e = Histogram(), Histogram(), Histogram()

    def observe(self, ttft_s, output_tokens, decode_s, total_s):
        with self.lock:
            self.ttft.observe(ttft_s)
            if output_tokens and output_tokens > 1 and decode_s:
                # the mean gap, once per gap: the engine reports the decode time, not each token's
                self.itl.observe(decode_s / (output_tokens - 1), output_tokens - 1)
            self.e2e.observe(total_s)

    def snapshot(self):
        with self.lock:
            return {k: (list(h.counts), h.sum, h.n) for k, h in
                    (("ttft", self.ttft), ("itl", self.itl), ("e2e", self.e2e))}


def _num(v, default=0):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else default


def render(m: dict, lat: dict) -> str:
    """The text for one scrape.  `m` is Service.metrics(), `lat` Latencies.snapshot()."""
    model = str((m.get("engine") or {}).get("model") or "strata").replace("\\", "\\\\").replace('"', '\\"')
    lab = f'model_name="{model}"'
    live, totals = m.get("live") or {}, m.get("totals") or {}
    out = []

    def metric(name, kind, help_, value):
        out.append(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name}{{{lab}}} {value}")

    busy = live.get("state") in ("reading", "generating")
    ctx = _num((m.get("engine") or {}).get("max_context"), 0)
    used = _num(live.get("prompt_tokens")) + _num(live.get("generated")) if busy else 0
    agg = live.get("agg") if isinstance(live.get("agg"), dict) else None
    # "parallel": live.running / live.waiting count the requests together (waiting: for a slot or the control lines)
    metric("vllm:num_requests_running", "gauge", "Requests reading their prompt or generating.",
           _num(live.get("running"), int(busy)))
    metric("vllm:num_requests_waiting", "gauge", "Requests waiting for their turn.",
           _num(live.get("queued")) + _num(live.get("waiting")))
    if agg:     # all slots: K/V tokens held (running requests' prompt + generated, idle slots' kept conversation) / slots x context
        metric("vllm:kv_cache_usage_perc", "gauge", "Share of the slots' context held by all slots (strata:kv_tokens_held / strata:kv_tokens_capacity).",
               _num(agg.get("kv_usage_perc")))
    else:
        metric("vllm:kv_cache_usage_perc", "gauge", "The running request's share of the context (1 = full).",
               round(min(1.0, used / ctx), 4) if ctx else 0)
    metric("vllm:prompt_tokens_total", "counter", "Prompt tokens of the finished requests.",
           _num(totals.get("prompt_tokens")))
    metric("vllm:generation_tokens_total", "counter", "Generated tokens.", _num(totals.get("output_tokens")))
    metric("vllm:request_success_total", "counter", "Finished requests.", _num(totals.get("requests")))
    metric("vllm:prefix_cache_queries_total", "counter", "Prompt tokens looked up in the prompt cache.",
           _num(totals.get("prompt_tokens")))
    metric("vllm:prefix_cache_hits_total", "counter", "Prompt tokens the prompt cache already held.",
           _num(totals.get("reused")))
    metric("vllm:spec_decode_num_draft_tokens_total", "counter", "Speculative draft tokens offered.",
           _num(totals.get("drafts_offered")))
    metric("vllm:spec_decode_num_accepted_tokens_total", "counter", "Speculative draft tokens accepted.",
           _num(totals.get("drafts_accepted")))
    metric("vllm:num_preemptions_total", "counter", "Preempted requests (Strata does not preempt).", 0)
    for name, key, help_ in (("vllm:time_to_first_token_seconds", "ttft", "Time to the first token."),
                             ("vllm:inter_token_latency_seconds", "itl", "Time between two tokens."),
                             ("vllm:e2e_request_latency_seconds", "e2e", "A request from start to end.")):
        counts, total, n = lat[key]
        out.append(f"# HELP {name} {help_}\n# TYPE {name} histogram")
        for b, c in zip(BUCKETS, counts):
            out.append(f'{name}_bucket{{{lab},le="{b}"}} {c}')
        out.append(f'{name}_bucket{{{lab},le="+Inf"}} {n}')
        out.append(f"{name}_sum{{{lab}}} {round(total, 6)}\n{name}_count{{{lab}}} {n}")
    strata(m, out, lab)
    return "\n".join(out) + "\n"


def strata(m: dict, out: list, lab: str):
    """The JSON's facts vLLM has no name for, under `strata:` and the JSON's key."""
    live, totals = m.get("live") or {}, m.get("totals") or {}
    hw, eng = m.get("hardware") or {}, m.get("engine") or {}
    reqs = m.get("requests") or []
    agg = live.get("agg") if isinstance(live.get("agg"), dict) else None

    typed = set()

    def metric(name, kind, help_, value, labels=""):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return                                       # unknown here (no GPU telemetry, an older engine): no sample
        if name not in typed:                            # one HELP / TYPE per family, before its first sample
            typed.add(name)
            out.append(f"# HELP strata:{name} {help_}\n# TYPE strata:{name} {kind}")
        out.append(f"strata:{name}{{{lab}{labels}}} {value}")

    for state in ("unloaded", "idle", "reading", "generating"):
        metric("live_state", "gauge", "1 for what the engine is doing over ALL slots: generating while any slot decodes, reading while "
               "none decodes and one reads (live.state).", int(live.get("state") == state), f',state="{state}"')
    newest = live.get("newest_request") if isinstance(live.get("newest_request"), dict) else {}
    for state in ("reading", "generating"):
        metric("newest_request_state", "gauge", "1 for the state of the NEWEST request only (live.newest_request.state); "
               "with several slots it is one of them.", int(newest.get("state") == state), f',state="{state}"')
    metric("live_tok_s", "gauge", "Decode rate of all slots together over the fixed window of strata:decode_tok_s{window=\"10s\"} "
           "(live.tok_s); 0 while no slot decodes.", live.get("tok_s") or 0)
    metric("newest_request_prefill_tok_s_mean", "gauge", "The engine's prompt reading rate averaged over the NEWEST request's new "
           "tokens (live.prefill_tok_s_mean); 0 while no slot reads.", live.get("prefill_tok_s_mean") or 0)
    metric("newest_request_prompt_read", "gauge", "Prompt tokens read so far by the NEWEST reading request (live.prompt_read).",
           live.get("prompt_read") or 0)
    slots_now = live.get("slots") if isinstance(live.get("slots"), list) else []
    if agg:
        for state in ("idle", "reading", "decoding", "parked"):
            metric("live_slots", "gauge", "The batch slots in each state: idle (empty), reading (prompt), decoding, parked (idle, "
                   "holding a conversation for its next turn).", _num((agg.get("slots") or {}).get(state)), f',state="{state}"')
        metric("kv_tokens_held", "gauge", "K/V tokens held by all slots (running: prompt + generated; idle: the kept conversation).",
               agg.get("kv_tokens_held"))
        metric("kv_tokens_capacity", "gauge", "Slots x the engine's context: the most K/V tokens the slots could hold.",
               agg.get("kv_tokens_capacity"))
        metric("decode_tok_s", "gauge", "Generated tokens per second of ALL slots: over the last window_s seconds (window=\"10s\"), "
               "and the mean over the wall-clock time some slot decoded since start (window=\"lifetime\").",
               agg.get("decode_tok_s_window"), ',window="10s"')
        metric("decode_tok_s", "gauge", "(see window=\"10s\")", agg.get("decode_tok_s_lifetime"), ',window="lifetime"')
        metric("prompt_read_tok_s", "gauge", "Prompt tokens read per second by all slots over the last 10 s (0 when none reads).",
               agg.get("prompt_read_tok_s_window"), ',window="10s"')
    elif slots_now:                                     # a server without the aggregate (metrics_agg.py): the plain count
        for state, slot_states in (("idle", ("idle",)), ("reading", ("reading",)),
                                   ("generating", ("generating", "decoding"))):
            metric("live_slots", "gauge", "The batch slots in each state (live.slots).",
                   sum(1 for x in slots_now if isinstance(x, dict) and x.get("state") in slot_states), f',state="{state}"')
    for x in slots_now:
        if isinstance(x, dict):
            sl = f',slot="{x.get("slot")}"'
            metric("slot_tok_s", "gauge", "One slot's decode rate over the last 10 s (not its mean since its first token); absent "
                   "before its first token.", x.get("tok_s") if x.get("state") == "decoding" else None, sl)
            metric("slot_tokens_held", "gauge", "K/V tokens one slot holds (running: prompt + generated).",
                   (x.get("prompt_tokens") or 0) + (x.get("generated") or 0) if x.get("state") != "idle" else x.get("held_tokens") or 0, sl)
    metric("engine_max_context", "gauge", "The engine's context (engine.max_context).", eng.get("max_context"))
    metric("totals_prompt_seconds_total", "counter", "SUM of the finished requests' prompt reading times (totals.prompt_ms); requests "
           "overlap across slots, so this exceeds wall-clock time - see strata:busy_seconds_total.",
           round((totals.get("prompt_ms") or 0) / 1000, 3))
    metric("totals_decode_seconds_total", "counter", "SUM of the finished requests' generating times (totals.decode_ms); overlaps "
           "across slots - see strata:busy_seconds_total.", round((totals.get("decode_ms") or 0) / 1000, 3))
    busy = m.get("busy") if isinstance(m.get("busy"), dict) else {}
    for kind in ("request", "prompt", "decode"):
        metric("busy_seconds_total", "counter", "WALL-CLOCK seconds in which at least one request was in flight (kind=\"request\"), "
               "at least one was reading its prompt (\"prompt\") or decoding (\"decode\"): the union of the request intervals, "
               "not their sum.", busy.get(f"{kind}_busy_s"), f',kind="{kind}"')
    cache_tiers(m, out, lab)
    last = reqs[0] if reqs else {}
    metric("last_hit_rate", "gauge", "The last request's expert cache hit rate (requests[0].hit_rate).",
           last.get("hit_rate"))
    metric("last_decode_tok_s", "gauge", "The last request's decode rate (requests[0].decode_tok_s).",
           last.get("decode_tok_s"))
    gpus = hw.get("gpus") or ([{"index": 0, "util": hw.get("gpu_util"), "mem_used": hw.get("gpu_mem_used"),
                                "mem_total": hw.get("gpu_mem_total"), "temp": hw.get("gpu_temp"),
                                "power": hw.get("gpu_power")}] if hw.get("gpu_util") is not None else [])
    for name, key, help_ in (("gpu_util", "util", "GPU busy, percent (hardware.gpu_util)."),
                             ("gpu_mem_used_bytes", "mem_used", "GPU memory in use (hardware.gpu_mem_used)."),
                             ("gpu_mem_total_bytes", "mem_total", "GPU memory (hardware.gpu_mem_total)."),
                             ("gpu_temp_celsius", "temp", "GPU temperature (hardware.gpu_temp)."),
                             ("gpu_power_watts", "power", "GPU power draw (hardware.gpu_power).")):
        for g in gpus:                                   # a family's samples together, one per card
            metric(name, "gauge", help_, g.get(key), f',gpu="{g.get("index")}"')
    metric("cpu", "gauge", "CPU busy, percent (hardware.cpu).", hw.get("cpu"))
    metric("ram_used_bytes", "gauge", "RAM in use (hardware.ram_used).", hw.get("ram_used"))
    metric("ram_total_bytes", "gauge", "RAM (hardware.ram_total).", hw.get("ram_total"))


def cache_tiers(m: dict, out: list, lab: str):
    """The conversation cache per tier (slot = batch slots in VRAM, ram = the RAM tier, nvme = the SSD tier): what it holds, what
    went in and out, what was lost.  Counters restart with the engine (a Prometheus counter reset)."""
    ct = m.get("cache_tiers")
    if not isinstance(ct, dict):
        return
    typed = set()

    def metric(name, kind, help_, value, labels=""):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return
        if name not in typed:
            typed.add(name)
            out.append(f"# HELP strata:{name} {help_}\n# TYPE strata:{name} {kind}")
        out.append(f"strata:{name}{{{lab}{labels}}} {value}")

    tiers = ("slot", "ram", "nvme")
    for t in tiers:
        metric("cache_parks_total", "counter", "Conversations stored in the tier (slot: a request ended leaving its conversation "
               "in the slot; ram: snapshots parked; nvme: conversations written to the SSD).", (ct.get("parks") or {}).get(t), f',tier="{t}"')
    for t in tiers:
        metric("cache_restores_total", "counter", "Cache hits served by the tier: a conversation read back from it instead of "
               "re-reading its prompt (slot: gave back; ram: restored or borrowed; nvme: read back from the SSD).",
               (ct.get("restores") or {}).get(t), f',tier="{t}"')
    for t in tiers:
        metric("cache_bytes_written_total", "counter", "Bytes written into the tier (ram: snapshot bytes parked; nvme: bytes "
               "written to the SSD; slot: none).", (ct.get("bytes_written") or {}).get(t) if t != "slot" else None, f',tier="{t}"')
    for t in tiers:
        metric("cache_bytes_read_total", "counter", "Bytes read back from the tier on restores (ram: snapshot bytes restored; nvme: "
               "bytes read from the SSD).", (ct.get("bytes_read") or {}).get(t) if t != "slot" else None, f',tier="{t}"')
    for t in tiers:
        ev = (ct.get("evicted") or {}).get(t) or {}
        for outcome in ("spilled", "dropped"):
            metric("cache_evictions_total", "counter", "Conversations leaving the tier, by outcome: spilled = handed to the next "
                   "tier (slot -> ram, ram -> nvme), dropped = lost (not parked, not written, not worth writing).",
                   ev.get(outcome) if (ev or ct.get("engine_counters") or t == "slot") else None, f',tier="{t}",outcome="{outcome}"')
    for t in tiers:
        for reason, n in sorted(((ct.get("dropped") or {}).get(t) or {}).items()):
            metric("cache_dropped_total", "counter", "Why conversations left a tier (nvme: cap = byte cap needed room, entries = "
                   "entry limit, ttl = idle TTL, unreadable / read_failed / write_failed; superseded / reclaimed / cleared are "
                   "not losses: a grown copy replaced it / it went back to RAM / cleared after an error).", n, f',tier="{t}",reason="{reason}"')
    cold = ct.get("cold") if isinstance(ct.get("cold"), dict) else {}
    metric("cache_cold_misses_total", "counter", "Finished requests with a prompt of at least strata:cache_cold_min_tokens of which "
           "the caches gave back less than strata:cache_cold_max_reused_percent: read from scratch.", cold.get("cold_misses"))
    metric("cache_cold_miss_read_tokens_total", "counter", "Prompt tokens those cold misses read.", cold.get("cold_read_tokens"))
    metric("cache_big_requests_total", "counter", "Finished requests with a prompt of at least strata:cache_cold_min_tokens.",
           cold.get("big_requests"))
    metric("cache_requests_total", "counter", "Finished requests (the denominator of the cold-miss rate).", cold.get("requests"))
    metric("cache_requests_reused_total", "counter", "Finished requests that got at least one prompt token from a cache.",
           cold.get("reused_requests"))
    metric("cache_cold_min_tokens", "gauge", "Prompt size from which a request counts as big (STRATA_COLD_MISS_MIN_TOKENS).",
           cold.get("min_tokens"))
    metric("cache_cold_max_reused_percent", "gauge", "A big request below this percent reused is a cold miss "
           "(STRATA_COLD_MISS_MAX_REUSED_PCT).", cold.get("max_reused_pct"))
    res = ct.get("resident") or {}
    for t in tiers:
        r = res.get(t) or {}
        metric("cache_resident_entries", "gauge", "Conversations held by the tier now.", r.get("entries"), f',tier="{t}"')
    for t in tiers:
        r = res.get(t) or {}
        metric("cache_resident_bytes", "gauge", "Bytes held by the tier now (ram / nvme).", r.get("bytes"), f',tier="{t}"')
    for t in tiers:
        r = res.get(t) or {}
        metric("cache_resident_tokens", "gauge", "K/V tokens held by the slots (tier slot only).", r.get("tokens"), f',tier="{t}"')
    for t in tiers:
        r = res.get(t) or {}
        metric("cache_capacity_bytes", "gauge", "The tier's byte budget (ram: --conversation-cache-mib; nvme: "
               "--conversation-spill-mib).", r.get("capacity_bytes"), f',tier="{t}"')
    for t in tiers:
        r = res.get(t) or {}
        metric("cache_capacity_entries", "gauge", "The tier's entry limit (slot: number of slots).", r.get("capacity_entries"),
               f',tier="{t}"')
    name = "strata:cache_restore_seconds"
    rs = ct.get("restore_seconds") or {}
    if rs:
        from serve.metrics_agg import RESTORE_BUCKETS
        out.append(f"# HELP {name} Seconds to bring a conversation back from the tier (nvme: the SSD read plus the copy into the "
                   f"slot; ram / slot: the copy).\n# TYPE {name} histogram")
        for t in tiers:
            counts, total, n = rs.get(t) or ([0] * len(RESTORE_BUCKETS), 0.0, 0)
            for b, c in zip(RESTORE_BUCKETS, counts):
                out.append(f'{name}_bucket{{{lab},tier="{t}",le="{b}"}} {c}')
            out.append(f'{name}_bucket{{{lab},tier="{t}",le="+Inf"}} {n}')
            out.append(f'{name}_sum{{{lab},tier="{t}"}} {round(total, 6)}\n{name}_count{{{lab},tier="{t}"}} {n}')
