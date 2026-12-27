"""slcheck.py の判定を、作った録音（線の大きさと消え方の分かる正弦波と雑音）で確かめる。台も模型も使わない"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "estimate"))
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import slcheck as sl  # noqa: E402

RATE = 48000
SLS, BLOCKS, HOLD = (13, 14, 15), (6, 7), 0.4
VOICE = dict({n: 0 for n in op.FIELDS}, **{"C.ML": 1, "C.AR": 15, "C.DR": 8, "C.SL": 13, "C.EG": 1, "C.RR": 6, "M.TL": 63})
DEPTH = {12: -61.0, 13: -64.7, 14: -71.1, 15: -72.6}      # 段の大きさ（dBFS）。実チップの録音と同じほどの間隔
FALL = 110.0                                               # 離した後の速さ（dB/秒）


def recording(target, drift=0.0, noise=-63.0, lag=0.69):
    """的の段を target にした録音。drift は、押している間も下がり続ける速さ（dB/秒）、noise は全部の帯域を足した雑音（dBFS）。
    既定は、見分けの余裕を取るため、この表を作った台の床（約 −60dBFS）より少し静かにしてある"""
    s, plan, marks = sl.song(VOICE, 3, HOLD, SLS, BLOCKS, 8)
    rng = np.random.default_rng(5)
    x = rng.normal(0, 10 ** (noise / 20), int((s.time / mf.R + lag + 0.5) * RATE))

    def add(on, off, freq, db):
        t = np.arange(int((off - on + 0.15) * RATE)) / RATE
        i = int(round((on + lag) * RATE))
        # 頭の拾い方のずれで、線の位相は音ごとに変わる
        x[i:i + len(t)] += 10 ** (db(t, off - on) / 20) * np.sin(2 * np.pi * (freq * t + rng.random()))

    base = mf.FNUM * 3579545 / 72
    for m in marks:
        add(m, m + 0.03, base / 2 ** 12, lambda t, h: np.where(t < h, -20.0, -300.0))
    for b, copy, on, off in plan:
        deep = DEPTH[copy or target]
        add(on, off, base / 2 ** (19 - b),
            lambda t, h: np.maximum(-20 - 400 * t, deep + drift * (h - np.minimum(t, h))) - np.where(t > h, FALL * (t - h), 0))
    return x, plan, marks


def judged(*args, **kw):
    x, plan, marks = recording(*args, **kw)
    said = []
    found, d = sl.judge(sl.curves(x, RATE, plan, marks, VOICE["C.ML"]), SLS, BLOCKS, said.append)
    return found, "\n".join(said)


class SlCheckTest(unittest.TestCase):
    def test_finds_each_level(self):
        for want in SLS:
            found, said = judged(want)
            self.assertEqual(found, want, said)

    def test_no_copy_matches(self):
        found, said = judged(12)
        self.assertIsNone(found, said)
        self.assertIn("no copy matches", said)

    def test_does_not_decide_in_too_much_noise(self):
        found, said = judged(14, noise=-45.0)
        self.assertIsNone(found, said)
        self.assertIn("cannot tell the copies apart", said)

    def test_does_not_decide_before_the_sustain_level(self):
        found, said = judged(14, drift=30.0)
        self.assertIsNone(found, said)
        self.assertIn("still falling", said)

    def test_the_song_does_not_depend_on_the_value_being_decided(self):
        a = sl.song(dict(VOICE, **{"C.SL": 13}), 3, HOLD, SLS, BLOCKS, 2)[0].to_bytes()
        self.assertEqual(a, sl.song(dict(VOICE, **{"C.SL": 15}), 3, HOLD, SLS, BLOCKS, 2)[0].to_bytes())
        self.assertNotEqual(a, sl.song(dict(VOICE, **{"C.RR": 7}), 3, HOLD, SLS, BLOCKS, 2)[0].to_bytes())


if __name__ == "__main__":
    unittest.main()
