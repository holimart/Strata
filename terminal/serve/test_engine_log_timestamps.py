"""STRATA_ENGINE_LOG_TIMESTAMPS=1: a real pipe/process engine start puts a time in front of each stderr line of its log, and the
readers of that log (the conversation cache counters) still understand the lines.  Off by default: the log is as before."""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from serve import metrics_agg
from serve.server import ConvCacheLog, StrataEngine

FAKE = r'''
import sys
sys.stderr.write("strata serve: conversation cache: parked 5000 tokens in 12.0 ms; parked=1 bytes=1048576 evictions=0 snapshot_bytes=1048576\n")
sys.stderr.write("strata batch: slot 1 gave back 4000 tokens of this conversation (all it holds) in 2.0 ms\n")
sys.stderr.flush()
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
'''


class Stamps(unittest.TestCase):
    def start(self, stamped):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        exe = root / "native.py"
        exe.write_text("#!" + sys.executable + "\n" + FAKE)
        exe.chmod(0o700)
        log = root / "engine.log"
        env = dict(os.environ)
        env.pop("STRATA_ENGINE_LOG_TIMESTAMPS", None)
        if stamped:
            env["STRATA_ENGINE_LOG_TIMESTAMPS"] = "1"
        e = StrataEngine(str(exe), [], log=str(log), env=env)
        self.addCleanup(e.close)
        deadline = time.time() + 5
        while time.time() < deadline and log.read_text().count("\n") < 2:
            time.sleep(0.02)
        return e, log

    def test_every_line_gets_a_time_and_the_counters_still_read_it(self):
        e, log = self.start(True)
        lines = log.read_text().splitlines()
        stamped = [x for x in lines if "conversation cache:" in x or "gave back" in x]
        self.assertEqual(len(stamped), 2)
        self.assertTrue(all(metrics_agg.LOG_TS.match(x) for x in stamped), stamped)
        st = ConvCacheLog().poll(str(log), 0)
        self.assertEqual(st["parks"], 1)
        self.assertEqual(st["tiers"]["restores"]["slot"], 1)

    def test_off_by_default(self):
        e, log = self.start(False)
        lines = [x for x in log.read_text().splitlines() if "conversation cache:" in x]
        self.assertEqual(len(lines), 1)
        self.assertFalse(metrics_agg.LOG_TS.match(lines[0]))
        self.assertEqual(ConvCacheLog().poll(str(log), 0)["tiers"]["parks"]["ram"], 1)


if __name__ == "__main__":
    unittest.main()
