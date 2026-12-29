"""Read-only cache lookup for a scheduler in front of the engine (gateway queue by KV hits), and the keep / stage hint box.

`POST /v1/cache/lookup`  {"messages": [...], "tools": [...]}  or  {"prompt_ids": [...]}  ->
    {"available": true, "prompt_tokens": N,
     "slot": {"slot": b, "tokens": n}, "ram": {"tokens": n, "entry": serial}, "nvme": {"tokens": n, "entry": serial, "bytes": B},
     "best": "slot"|"ram"|"nvme"|"none", "matched_tokens": n, "new_tokens": N - n, "restore_ms": est, "answer_ms": ...}
No side effects: the engine's `CCQ` control line only reads (no LRU touch, no park, no read).  It is answered between two batch
windows or two prompt requests, so while one long prompt is being read the answer can take a chunk (seconds); the call has a
timeout and then says {"available": false, "reason": ...} - a scheduler treats that as "unknown".

`POST /v1/cache/hint`  {"keep": [{"tier": "ram", "entry": 7}], "stage": [{"tier": "nvme", "entry": 9, "want": "ram"}], "ttl_s": 120}
`GET  /v1/cache/hint`  -> the hints now in force.  This only RECORDS the hints (bounded, expiring) so
a prefetch / eviction policy can read them; nothing here moves data.
"""
from __future__ import annotations

import itertools
import threading
import time

# restore cost model (tokens/s of a cold read, bytes/s of the NVMe read, RAM -> GPU copy); defaults from one measured single-GPU host
# (NVMe median 1.69 s per 2.9-3.1 GiB entry, restore copy 0.1-0.3 s, prefill 1.4-2.7 k tok/s)
PREFILL_TOK_S = 1900.0
NVME_BYTES_S = 1.8e9
RAM_RESTORE_MS = 150.0
SLOT_COPY_MS = 100.0   # estimate: the slot already holds the KV; admission copies it between the main sessions and the slot (log: 150-180 ms for 3-5 GiB, but nothing is read)
KB_PER_TOKEN = 20.9 * 1024


def parse_ccq(line: str) -> tuple[int, dict] | None:
    """`CCQ <qid> slot=<b>:<n> ram=<n>:<serial> nvme=<n>:<serial>:<bytes> n=<prompt tokens>` -> (qid, fields)."""
    f = line.split()
    if len(f) < 6 or f[0] != "CCQ":
        return None
    try:
        qid = int(f[1])
        kv = dict(x.split("=", 1) for x in f[2:])
        sb, sn = (int(v) for v in kv["slot"].split(":"))
        rn, rs = (int(v) for v in kv["ram"].split(":"))
        nn, ns, nb = (int(v) for v in kv["nvme"].split(":"))
        n = int(kv["n"])
    except (ValueError, KeyError):
        return None
    return qid, {"n": n, "slot": (sb, sn), "ram": (rn, rs), "nvme": (nn, ns, nb)}


def describe(raw: dict) -> dict:
    """The engine's three matches -> the longest prefix, its tier and an estimate of the time to have it on the GPU."""
    n = raw["n"]
    (sb, sn), (rn, rs), (nn, ns, nb) = raw["slot"], raw["ram"], raw["nvme"]
    cands = [("slot", sn, SLOT_COPY_MS if sn else 0.0), ("ram", rn, RAM_RESTORE_MS if rn else 0.0),
             ("nvme", nn, (nb / NVME_BYTES_S * 1000.0 + RAM_RESTORE_MS) if nn else 0.0)]
    # the tier that leaves the least to do: restore time + reading the rest of the prompt
    best, matched, restore_ms = "none", 0, 0.0
    cost = n / PREFILL_TOK_S * 1000.0
    for tier, m, r in cands:
        if m <= 0:
            continue
        c = r + (n - m) / PREFILL_TOK_S * 1000.0
        if c < cost:
            best, matched, restore_ms, cost = tier, m, r, c
    return {"available": True, "prompt_tokens": n, "slot": {"slot": sb, "tokens": sn}, "ram": {"tokens": rn, "entry": rs},
            "nvme": {"tokens": nn, "entry": ns, "bytes": nb}, "best": best, "matched_tokens": matched,
            "new_tokens": n - matched, "restore_ms": round(restore_ms, 1), "est_gpu_ms": round(cost, 1)}


class CcqMailbox:
    """Request / response matching for CCQ lines: the writer sends `CCQ qid ids`, the engine's reader thread calls `deliver`."""

    def __init__(self) -> None:
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._wait: dict[int, tuple[threading.Event, list]] = {}

    def ask(self, send, ids: list[int], timeout: float) -> dict | None:
        qid = next(self._ids)
        ev, box = threading.Event(), []
        with self._lock:
            self._wait[qid] = (ev, box)
        try:
            send("CCQ %d %s" % (qid, ",".join(str(int(i)) for i in ids)))
            if not ev.wait(timeout):
                return None
            return box[0] if box else None
        finally:
            with self._lock:
                self._wait.pop(qid, None)

    def deliver(self, line: str) -> bool:
        p = parse_ccq(line)
        if p is None:
            return False
        qid, raw = p
        with self._lock:
            w = self._wait.get(qid)
        if w is None:
            return True          # a late answer: nobody waits
        w[1].append(raw)
        w[0].set()
        return True


class HintBox:
    """Keep / stage hints from the scheduler, bounded and expiring.  Records only; a prefetch policy reads `current()`."""
    MAX = 64

    def __init__(self, clock=time.monotonic) -> None:
        self._clock, self._lock, self._items = clock, threading.Lock(), []

    def put(self, body: dict) -> dict:
        ttl = max(1.0, min(float(body.get("ttl_s") or 120.0), 900.0))
        now = self._clock()
        add = []
        for kind in ("keep", "stage"):
            for it in (body.get(kind) or [])[: self.MAX]:
                if isinstance(it, dict) and it.get("tier") in ("slot", "ram", "nvme") and isinstance(it.get("entry"), int):
                    add.append({"kind": kind, "tier": it["tier"], "entry": it["entry"], "want": it.get("want"),
                                "rank": it.get("rank"), "until": now + ttl})
        with self._lock:
            self._items = [x for x in self._items if x["until"] > now][-self.MAX * 2:] + add
        return {"accepted": len(add)}

    def current(self) -> dict:
        now = self._clock()
        with self._lock:
            live = [dict(x, ttl_left_s=round(x["until"] - now, 1)) for x in self._items if x["until"] > now]
        for x in live:
            x.pop("until")
        return {"keep": [x for x in live if x["kind"] == "keep"], "stage": [x for x in live if x["kind"] == "stage"]}
