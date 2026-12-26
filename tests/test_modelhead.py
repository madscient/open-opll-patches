"""modelhead の描き方の試験。描いた頭が、前の音に左右されないことと、経路のコンデンサの掛け方。"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for d in ("estimate", "analysis", "harness"):
    sys.path.insert(0, str(ROOT / d))
import modelhead as mh  # noqa: E402
import opllpatch as op  # noqa: E402

# 立ち上がりが 1ms ほどかかるモジュレータ。前の音が底まで落ちていないと、ここが速くなって頭の形が変わる
VOICE = dict({n: 0 for n in op.FIELDS}, **{"C.ML": 1, "C.AR": 13, "C.DR": 8, "C.SL": 6, "C.RR": 13, "M.ML": 1, "M.AR": 11, "M.DR": 15, "M.SL": 8, "M.RR": 13, "M.TL": 21})


def heads(block, times=None):
    old = mh.KILL_ON, mh.KILL_OFF, mh.VOICE, mh.KEY
    if times:
        mh.KILL_ON, mh.KILL_OFF, mh.VOICE, mh.KEY = times
    try:
        y, _ = mh.render([VOICE] * 16, block, 0.010, seed=4)
    finally:
        mh.KILL_ON, mh.KILL_OFF, mh.VOICE, mh.KEY = old
    y = y - y[:, :60].mean(axis=1, keepdims=True)
    start = [int(np.argmax(np.abs(q) > 0.3 * np.abs(q).max())) for q in y]
    return [q[s - 40:s + 250] for q, s in zip(y, start)]


def nearest_db(a, refs):
    return 10 * np.log10(min(((np.roll(a, k)[10:-10] - r[10:-10]) ** 2).sum() / (r ** 2).sum() for r in refs for k in range(-6, 7)))


@unittest.skipUnless(mh.ENGINE.exists(), "NukedEngineApi.dll is not built")
class RenderTest(unittest.TestCase):
    def test_previous_note_is_gone(self):
        for block in (2, 4):
            refs = heads(block, (0.0005, 0.04, 0.10, 0.15))
            self.assertLess(np.median([nearest_db(h, refs) for h in heads(block)]), -24)

    def test_short_kill_is_noticed(self):
        refs = heads(4, (0.0005, 0.04, 0.10, 0.15))
        self.assertGreater(np.median([nearest_db(h, refs) for h in heads(4, (0.0005, 0.006, 0.010, 0.0115))]), -20)


class CoupleTest(unittest.TestCase):
    def test_gain_at_low_and_high(self):
        rate = 48000
        t = np.arange(int(0.2 * rate)) / rate
        quiet = np.zeros(int(mh.BEFORE * rate))
        for f in (50.0, 2000.0):
            y = mh.couple(np.concatenate([quiet, np.sin(2 * np.pi * f * t)])[None, :], rate)[0]
            want = np.prod([f / np.hypot(f, c) for c in mh.COUPLING])
            self.assertAlmostEqual(np.abs(y[-rate // 20:]).max(), want, delta=0.01)


if __name__ == "__main__":
    unittest.main()
