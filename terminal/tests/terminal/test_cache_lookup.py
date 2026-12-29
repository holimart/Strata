"""The read-only cache lookup (engine `CCQ` line) and the keep / stage hint box: parsing, tier choice, mailbox, expiry."""
import threading
import unittest

from serve.server_parts.cache_lookup import CcqMailbox, HintBox, describe, parse_ccq


class ParseAndDescribe(unittest.TestCase):
    def test_parse(self):
        qid, raw = parse_ccq("CCQ 7 slot=3:120000 ram=100000:41 nvme=90000:12:2000000000 n=125000")
        self.assertEqual(qid, 7)
        self.assertEqual(raw["slot"], (3, 120000))
        self.assertEqual(raw["nvme"], (90000, 12, 2000000000))
        self.assertIsNone(parse_ccq("CCQ x"))
        self.assertIsNone(parse_ccq("DONE"))

    def test_slot_beats_ram_beats_nvme_beats_cold(self):
        n = 130000
        slot = describe({"n": n, "slot": (2, 128000), "ram": (0, 0), "nvme": (0, 0, 0)})
        ram = describe({"n": n, "slot": (-1, 0), "ram": (128000, 5), "nvme": (0, 0, 0)})
        nvme = describe({"n": n, "slot": (-1, 0), "ram": (0, 0), "nvme": (128000, 6, 3_000_000_000)})
        cold = describe({"n": n, "slot": (-1, 0), "ram": (0, 0), "nvme": (0, 0, 0)})
        self.assertEqual([x["best"] for x in (slot, ram, nvme, cold)], ["slot", "ram", "nvme", "none"])
        self.assertTrue(slot["est_gpu_ms"] < ram["est_gpu_ms"] < nvme["est_gpu_ms"] < cold["est_gpu_ms"])
        self.assertEqual(slot["new_tokens"], 2000)

    def test_tiny_match_not_worth_a_huge_restore(self):
        # 500 matched tokens behind a 3 GB read: re-reading the prompt is cheaper
        d = describe({"n": 800, "slot": (-1, 0), "ram": (0, 0), "nvme": (500, 1, 3_000_000_000)})
        self.assertEqual(d["best"], "none")


class Mailbox(unittest.TestCase):
    def test_roundtrip_and_timeout(self):
        box, sent = CcqMailbox(), []

        def send(line):
            sent.append(line)
            qid = int(line.split()[1])
            threading.Timer(0.02, lambda: box.deliver(f"CCQ {qid} slot=-1:0 ram=5:1 nvme=0:0:0 n=9")).start()

        raw = box.ask(send, [1, 2, 3], 2.0)
        self.assertEqual(sent[0].split()[2], "1,2,3")
        self.assertEqual(raw["ram"], (5, 1))
        self.assertIsNone(CcqMailbox().ask(lambda l: None, [1], 0.05))
        self.assertFalse(box.deliver("junk"))
        self.assertTrue(box.deliver("CCQ 999 slot=-1:0 ram=0:0 nvme=0:0:0 n=1"))   # a late answer is dropped quietly


class Hints(unittest.TestCase):
    def test_expiry_and_bound(self):
        t = [0.0]
        h = HintBox(clock=lambda: t[0])
        self.assertEqual(h.put({"keep": [{"tier": "ram", "entry": 1}], "stage": [{"tier": "nvme", "entry": 2, "want": "ram"},
                                                                                {"tier": "bogus", "entry": 3}], "ttl_s": 10})["accepted"], 2)
        cur = h.current()
        self.assertEqual(len(cur["keep"]), 1)
        self.assertEqual(cur["stage"][0]["want"], "ram")
        t[0] = 11.0
        self.assertEqual(h.current(), {"keep": [], "stage": []})


if __name__ == "__main__":
    unittest.main()
