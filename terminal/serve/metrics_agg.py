"""serve/metrics_agg.py - what /metrics and the Monitor say about ALL slots and ALL cache tiers, not the newest request.

Pure helpers, no server state, so each is a unit test (serve/test_metrics_agg.py):

  note_tokens / window_rate   a slot's recent decode rate (tokens over the last few seconds, not over its whole life)
  RateWindow                  a fixed-window rate of a monotonic counter (all slots together), plus its lifetime mean
  IntervalUnion               wall-clock busy time = the UNION of the requests' intervals (a sum of per-request times
                              counts 8 parallel requests 8 times)
  slot_states / aggregate     slots per state (idle / reading / decoding / parked) and the KV tokens they hold
  TierCounters                the conversation cache per tier (slot, RAM, NVMe) read from the engine's log lines
  cold_miss                   a request whose big prompt was read mostly from scratch
  strip_log_timestamp         the optional "[YYYY-mm-dd HH:MM:SS.mmm] " the server puts before each engine log line

Tier names: "slot" = the engine's batch slots (VRAM), "ram" = the conversation cache in RAM, "nvme" = its SSD tier.
"""
from __future__ import annotations

import collections
import os
import re
import threading
import time

WINDOW_S = 10.0                 # the fixed window of the aggregate and per-slot rates
SLOT_SAMPLE_GAP_S = 0.25        # a slot keeps one (time, generated) sample per this many seconds
TIERS = ("slot", "ram", "nvme")

# ---- engine log lines with a timestamp -----------------------------------------------------------------------------
LOG_TS = re.compile(r"^\[\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d+)?\] ")


def strip_log_timestamp(line: str) -> str:
    """The engine's line without the timestamp the server may have put in front of it (no timestamp: unchanged)."""
    return LOG_TS.sub("", line, count=1)


def log_timestamp(now: float | None = None) -> str:
    t = time.time() if now is None else now
    return time.strftime("[%Y-%m-%d %H:%M:%S", time.localtime(t)) + f".{round(t * 1000) % 1000:03d}] "


LOG_TS_ML = re.compile(r"^\[\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d+)?\] ", re.M)


def pump_stderr(src, dst, clock=time.time) -> None:
    """Copy the engine's stderr lines to its log file, each with a timestamp in front (`[2026-12-05 10:11:12.345] `), so a stall
    in the throughput can be placed in time.  Ends with the pipe.  `dst` is the server's append-mode log handle."""
    try:
        for line in iter(src.readline, ""):
            dst.write(log_timestamp(clock()) + line)
            dst.flush()
    except (OSError, ValueError):
        pass


def timestamps_wanted(env=None) -> bool:
    """STRATA_ENGINE_LOG_TIMESTAMPS=1 puts a timestamp before each line of the engine's log (default off)."""
    v = (env if env is not None else os.environ).get("STRATA_ENGINE_LOG_TIMESTAMPS", "")
    return v.strip().lower() in ("1", "true", "yes", "on")


# ---- per-slot recent rate ------------------------------------------------------------------------------------------
def note_tokens(live: dict, generated: int, now: float | None = None) -> None:
    """Remember (time, generated) in the slot's own record, at most one sample per SLOT_SAMPLE_GAP_S."""
    now = time.time() if now is None else now
    s = live.get("_rate")
    if s is None:
        s = live["_rate"] = collections.deque(maxlen=int(2 * WINDOW_S / SLOT_SAMPLE_GAP_S) + 8)
    if not s or now - s[-1][0] >= SLOT_SAMPLE_GAP_S:
        s.append((now, generated))


def window_rate(live: dict, now: float, window: float = WINDOW_S):
    """Tokens per second over the last `window` seconds of a slot's decode; None before its first token.  A slot that
    stalled (others read their prompts) shows its true low rate, not the mean of its whole life."""
    ft, gen = live.get("first_token"), live.get("generated") or 0
    if not ft:
        return None
    base_t, base_n = ft, 0                      # until the window is full: since the first token
    for t, n in live.get("_rate") or ():
        if t <= now - window:
            base_t, base_n = t, n               # the newest sample at or before the window's start
        else:
            break
    span = max(now - base_t, 1.0)               # (a floor, so one token a moment ago is not a huge rate)
    return max(0.0, (gen - base_n) / span)


class RateWindow:
    """The rate of a monotonic counter over a fixed window, and its mean since the first sample.  `sample()` is called
    about once a second (the telemetry tick) and at every scrape."""

    def __init__(self, window: float = WINDOW_S, keep: float = 120.0):
        self.window, self.keep = window, keep
        self.s = collections.deque()
        self.lock = threading.Lock()

    def sample(self, value: float, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self.lock:
            if self.s and now - self.s[-1][0] < 0.2:
                self.s[-1] = (now, max(value, self.s[-1][1]))
            else:
                self.s.append((now, value))
            while len(self.s) > 2 and self.s[1][0] < now - self.keep:
                self.s.popleft()

    def rate(self, now: float | None = None):
        """(value now - value one window ago) / window; shorter while the history is shorter; None: no history."""
        now = time.time() if now is None else now
        with self.lock:
            if len(self.s) < 2:
                return None
            last_t, last_v = self.s[-1]
            base_t, base_v = self.s[0]
            for t, v in self.s:
                if t <= now - self.window:
                    base_t, base_v = t, v
                else:
                    break
            span = last_t - base_t
            if span < 0.5:
                return None
            return max(0.0, (last_v - base_v) / span)


class IntervalUnion:
    """Total length of the union of [start, end] intervals.  Closed intervals older than `horizon` seconds are folded
    into one number (a request that long is clipped at the fold, an error below the scrape noise)."""

    def __init__(self, horizon: float = 3600.0):
        self.horizon = horizon
        self.closed = 0.0                       # the folded total
        self.cut = 0.0                          # intervals are kept from here on
        self.iv: list[tuple[float, float]] = []
        self.lock = threading.Lock()

    def add(self, start: float, end: float) -> None:
        if start is None or end is None or end <= start:
            return
        with self.lock:
            start = max(start, self.cut)
            if end <= start:
                return
            self.iv.append((start, end))
            self._fold(end)

    def _fold(self, now: float) -> None:
        self.iv.sort()
        merged: list[list[float]] = []
        for a, b in self.iv:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        keep, cut = [], now - self.horizon
        for a, b in merged:
            if b < cut:
                self.closed += b - a
                self.cut = max(self.cut, b)
            else:
                keep.append((a, b))
        self.iv = keep

    def total(self, now: float | None = None, open_intervals=()) -> float:
        """Busy seconds so far: the closed ones and the still-running ones `open_intervals` [(start, None-or-end)] up to `now`."""
        now = time.time() if now is None else now
        with self.lock:
            ivs = list(self.iv)
            closed = self.closed
        for a, b in open_intervals:
            if a is not None:
                ivs.append((max(a, self.cut), now if b is None else b))
        ivs.sort()
        total, cur_a, cur_b = 0.0, None, None
        for a, b in ivs:
            if b <= a:
                continue
            if cur_b is None or a > cur_b:
                if cur_b is not None:
                    total += cur_b - cur_a
                cur_a, cur_b = a, b
            else:
                cur_b = max(cur_b, b)
        if cur_b is not None:
            total += cur_b - cur_a
        return closed + total


# ---- slots ---------------------------------------------------------------------------------------------------------
def slot_states(slots) -> dict:
    """Slots per state: idle (empty), reading, decoding, parked (idle but holding a conversation for its next turn)."""
    n = {"idle": 0, "reading": 0, "decoding": 0, "parked": 0}
    for x in slots or ():
        st = x.get("state")
        if st == "idle":
            n["parked" if (x.get("held_tokens") or 0) > 0 else "idle"] += 1
        elif st in ("reading", "decoding"):
            n[st] += 1
    return n


def aggregate(slots, max_context: int | None, now: float | None = None) -> dict:
    """What all the slots together are doing: counts per state, the K/V tokens they hold, the summed recent decode rate
    and the prompt tokens being read.  `slots` = the server's slots_view()."""
    now = time.time() if now is None else now
    slots = list(slots or ())
    held = 0
    for x in slots:
        if x.get("state") == "idle":
            held += x.get("held_tokens") or 0
        else:
            held += (x.get("prompt_tokens") or 0) + (x.get("generated") or 0)
    cap = (max_context or 0) * len(slots)
    rates = [x.get("tok_s") for x in slots if x.get("state") == "decoding" and x.get("tok_s") is not None]
    return {"slots": slot_states(slots), "kv_tokens_held": held, "kv_tokens_capacity": cap,
            "kv_usage_perc": round(min(1.0, held / cap), 4) if cap else 0.0,
            "decode_tok_s_slots": round(sum(rates), 1),
            "reading_prompt_tokens": sum(max(0, (x.get("prompt_tokens") or 0) - (x.get("prompt_read") or 0))
                                         for x in slots if x.get("state") == "reading")}


def aggregate_state(states: dict, loaded: bool = True) -> str:
    """The server's state over all slots: decoding when any slot decodes (the answer is flowing), else reading."""
    if states.get("decoding"):
        return "decoding"
    if states.get("reading"):
        return "reading"
    return "idle" if loaded else "unloaded"


# ---- cold misses ---------------------------------------------------------------------------------------------------
def cold_thresholds(env=None) -> tuple[int, float]:
    e = env if env is not None else os.environ
    try:
        n = int(e.get("STRATA_COLD_MISS_MIN_TOKENS", "8192"))
    except ValueError:
        n = 8192
    try:
        x = float(e.get("STRATA_COLD_MISS_MAX_REUSED_PCT", "20"))
    except ValueError:
        x = 20.0
    return n, x / 100.0


def cold_miss(prompt_tokens: int, reused: int, min_tokens: int = 8192, max_reused: float = 0.2) -> bool:
    """A request with a big prompt (>= min_tokens) of which the caches gave back less than max_reused: it was read from
    scratch.  Small prompts are not misses worth counting (re-reading them is cheap)."""
    return bool(prompt_tokens and prompt_tokens >= min_tokens and (reused or 0) < max_reused * prompt_tokens)


# ---- the conversation cache per tier -------------------------------------------------------------------------------
RESTORE_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)


class SecondsHistogram:
    def __init__(self):
        self.counts = [0] * len(RESTORE_BUCKETS)
        self.sum, self.n = 0.0, 0

    def observe(self, v: float) -> None:
        for i, b in enumerate(RESTORE_BUCKETS):
            if v <= b:
                self.counts[i] += 1
        self.sum += v
        self.n += 1

    def as_tuple(self):
        return (list(self.counts), self.sum, self.n)


class TierCounters:
    """Counters and gauges per cache tier, from the engine's log lines (the engine's `conversation cache:` and `batch:
    slot` lines; its `tiers` line carries the counters only the engine knows: SSD bytes and why entries left).

    Every counter is an int that only grows within one engine run; a new run starts a new instance (a counter reset
    that Prometheus handles).  Where the engine says nothing (an older engine without the `tiers` line) the Python-side
    counts stay and the engine-only ones read 0 / are absent from `engine_tiers`.
    """
    KV = re.compile(r"(\w+)=(\d+)")
    PARKED = re.compile(r"conversation cache: (parked|skipped) (\d+) tokens(.*?) in ([\d.]+) ms; parked=(\d+) bytes=(\d+)"
                        r"(?: evictions=(\d+))?(?: snapshot_bytes=(\d+))?")
    RESTORED = re.compile(r"conversation cache: restored (\d+) tokens \((\w+)\) in ([\d.]+) ms; parked=(\d+) bytes=(\d+)"
                          r"(?:; tier=(\w+))?(?: restored_bytes=(\d+))?")
    BORROWED = re.compile(r"conversation cache: borrowed (\d+) tokens from a parked conversation, which stays parked, in ([\d.]+) ms")
    SPILLED = re.compile(r"conversation cache: spilled (\d+) tokens to the SSD tier \(([^)]*)\) in ([\d.]+) ms; on SSD (\d+), (\d+) MiB")
    READ_BACK = re.compile(r"conversation cache: read (\d+) tokens back from the SSD tier in ([\d.]+) ms.*?on SSD (\d+), (\d+) MiB")
    TAKEN_BACK = re.compile(r"conversation cache: took (\d+) tokens back from the SSD writer, still in RAM, in ([\d.]+) ms")
    READ_FAIL = re.compile(r"conversation cache: could not read (\d+) tokens back from the SSD tier")
    SPILL_FAIL = re.compile(r"conversation cache: could not spill")
    NOT_WORTH = re.compile(r"conversation cache: not spilling (\d+) tokens")
    SSD_TIER = re.compile(r"conversation cache: SSD tier in .*?up to (\d+) MiB")
    GAVE_BACK = re.compile(r"strata batch: slot (\d+) gave back (\d+) tokens of this conversation .*? in ([\d.]+) ms")
    NOT_PARKED = re.compile(r"conversation cache: slot (\d+) not parked before its overwrite")
    SUPERSEDED = re.compile(r"conversation cache: dropped (\d+) superseded")
    TIERS = re.compile(r"conversation cache: tiers (.*)$")
    EVICTED = re.compile(r"conversation cache: evicted (\d+) parked conversation")

    def __init__(self):
        z = lambda: {t: 0 for t in TIERS}                 # noqa: E731
        self.parks, self.restores = z(), z()
        self.bytes_written, self.bytes_read = z(), z()
        self.restore_s = {t: SecondsHistogram() for t in TIERS}
        self.evicted = {t: {"spilled": 0, "dropped": 0} for t in TIERS}
        self.dropped = {t: {} for t in TIERS}              # tier -> reason -> count
        self.resident = {t: {"entries": None, "bytes": None, "capacity_bytes": None} for t in TIERS}
        self.engine_tiers = {}                             # the last `tiers` line's numbers (engine-side counters)
        self.pending_read_ms = None                        # an SSD read-back waits for its restore line
        self.last_event_at = None
        self.from_slot_parks = 0

    def _drop(self, tier, reason, n=1):
        d = self.dropped[tier]
        d[reason] = d.get(reason, 0) + n

    def feed(self, line: str, now: float | None = None) -> bool:
        """Count one engine log line; True when it was a cache line."""
        if "conversation cache:" not in line and "gave back" not in line:
            return False
        now = time.time() if now is None else now
        m = self.PARKED.search(line)
        if m:
            kind, _tok, what, ms, parked, nbytes, ev, snap = m.groups()
            ram = self.resident["ram"]
            ram["entries"], ram["bytes"] = int(parked), int(nbytes)
            if kind == "parked":
                self.parks["ram"] += 1
                self.bytes_written["ram"] += int(snap) if snap else 0
                if "from slot" in what:
                    self.evicted["slot"]["spilled"] += 1
                    self.from_slot_parks += 1
            self.last_event_at = now
            return True
        m = self.RESTORED.search(line)
        if m:
            _tok, _what, ms, parked, nbytes, tier, rbytes = m.groups()
            ram = self.resident["ram"]
            ram["entries"], ram["bytes"] = int(parked), int(nbytes)
            seconds = float(ms) / 1000
            if tier == "ssd" or (tier is None and self.pending_read_ms is not None):
                seconds += (self.pending_read_ms or 0.0) / 1000
                t = "nvme"
            else:
                t = "ram"
            self.pending_read_ms = None
            self.restores[t] += 1
            self.restore_s[t].observe(seconds)
            self.bytes_read[t] += int(rbytes) if rbytes else 0
            self.last_event_at = now
            return True
        m = self.BORROWED.search(line)
        if m:
            self.restores["ram"] += 1
            self.restore_s["ram"].observe(float(m.group(2)) / 1000)
            return True
        m = self.GAVE_BACK.search(line)
        if m:
            self.restores["slot"] += 1
            self.restore_s["slot"].observe(float(m.group(3)) / 1000)
            return True
        m = self.SPILLED.search(line)
        if m:
            self.parks["nvme"] += 1
            n, mib = int(m.group(4)), int(m.group(5))
            r = self.resident["nvme"]
            r["entries"], r["bytes"] = n, mib << 20
            return True
        m = self.READ_BACK.search(line)
        if m:
            self.pending_read_ms = float(m.group(2))
            r = self.resident["nvme"]
            r["entries"], r["bytes"] = int(m.group(3)), int(m.group(4)) << 20
            return True
        m = self.TAKEN_BACK.search(line)
        if m:
            self.pending_read_ms = float(m.group(2))
            return True
        if self.READ_FAIL.search(line):
            self._drop("nvme", "read_failed")
            return True
        if self.SPILL_FAIL.search(line):
            self._drop("ram", "spill_failed")
            return True
        if self.NOT_WORTH.search(line):
            self._drop("ram", "not_worth_spilling")
            return True
        m = self.NOT_PARKED.search(line)
        if m:
            self.evicted["slot"]["dropped"] += 1
            self._drop("slot", "not_parked_before_overwrite")
            return True
        if "allocation failed; skip parking slot" in line:
            self.evicted["slot"]["dropped"] += 1
            self._drop("slot", "allocation_failed")
            return True
        m = self.SUPERSEDED.search(line)
        if m:
            self._drop("ram", "superseded", int(m.group(1)))
            return True
        m = self.SSD_TIER.search(line)
        if m:
            self.resident["nvme"]["capacity_bytes"] = int(m.group(1)) << 20
            return True
        m = self.TIERS.search(line)
        if m:
            kv = {k: int(v) for k, v in self.KV.findall(m.group(1))}
            self._tiers(kv)
            return True
        return False

    def _tiers(self, kv: dict) -> None:
        """The engine's own counters (absolute values of this run)."""
        self.engine_tiers = kv
        ram, ssd = self.resident["ram"], self.resident["nvme"]
        ram["entries"], ram["bytes"] = kv.get("ram_entries", ram["entries"]), kv.get("ram_bytes", ram["bytes"])
        ram["capacity_bytes"] = kv.get("ram_cap_bytes", ram["capacity_bytes"])
        ssd["entries"] = kv.get("ssd_entries", ssd["entries"])
        ssd["bytes"] = kv.get("ssd_bytes", ssd["bytes"])
        if kv.get("ssd_cap_bytes"):
            ssd["capacity_bytes"] = kv["ssd_cap_bytes"]
        self.bytes_written["nvme"] = kv.get("ssd_put_bytes", self.bytes_written["nvme"])
        self.bytes_read["nvme"] = kv.get("ssd_take_bytes", self.bytes_read["nvme"])
        self.parks["nvme"] = max(self.parks["nvme"], kv.get("ssd_puts", 0))
        self.evicted["ram"]["spilled"] = kv.get("ram_evict_spilled", self.evicted["ram"]["spilled"])
        self.evicted["ram"]["dropped"] = kv.get("ram_evict_dropped", self.evicted["ram"]["dropped"])
        for reason in ("cap", "entries", "ttl", "unreadable"):
            if f"ssd_drop_{reason}" in kv:
                self.dropped["nvme"][reason] = kv[f"ssd_drop_{reason}"]
        for reason in ("superseded", "reclaimed", "cleared"):       # not losses: replaced by a grown copy / back in RAM / cleared
            if f"ssd_drop_{reason}" in kv:
                self.dropped["nvme"][reason] = kv[f"ssd_drop_{reason}"]
        if "ssd_put_failed" in kv:
            self.dropped["nvme"]["write_failed"] = kv["ssd_put_failed"]
        if kv.get("ssd_take_failed"):
            self.dropped["nvme"]["read_failed"] = max(self.dropped["nvme"].get("read_failed", 0), kv["ssd_take_failed"])

    LOSS_REASONS = ("cap", "entries", "ttl", "unreadable", "read_failed", "write_failed")

    def snapshot(self) -> dict:
        d = {"parks": dict(self.parks), "restores": dict(self.restores), "bytes_written": dict(self.bytes_written),
             "bytes_read": dict(self.bytes_read), "evicted": {t: dict(v) for t, v in self.evicted.items()},
             "dropped": {t: dict(v) for t, v in self.dropped.items()}, "resident": {t: dict(v) for t, v in self.resident.items()},
             "restore_seconds": {t: self.restore_s[t].as_tuple() for t in TIERS},
             "engine_counters": bool(self.engine_tiers)}
        d["ram_evicted_total"] = self.engine_tiers.get("ram_evictions")
        return d


def merge_cache_view(tiers: dict, slots: list, max_context, totals: dict, cold: dict, slot_parks: int = 0) -> dict:
    """The JSON /metrics' `cache_tiers`: TierCounters.snapshot() + slot residency + the request-level cold-miss counters."""
    out = dict(tiers)
    out["parks"] = {**out["parks"], "slot": slot_parks}          # a request that ended in a slot left its conversation there
    held = [x.get("held_tokens") or 0 for x in slots if x.get("state") == "idle"]
    out["resident"] = {t: dict(v) for t, v in out["resident"].items()}
    out["resident"]["slot"] = {"entries": sum(1 for h in held if h > 0), "bytes": None, "capacity_bytes": None,
                               "tokens": sum(held), "capacity_entries": len(slots)}
    out["cold"] = dict(cold)
    return out
