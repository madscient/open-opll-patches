"""録音から音の頭を探す所と、速さの表を貯める所の試験。

    py -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "estimate"))
import modfit as mf  # noqa: E402

RATE = 8000
SPACING = 4.0


def recording(starts, length, seconds):
    """starts の時刻から length 秒ずつ正弦波が鳴る、雑音のある録音"""
    x = np.random.default_rng(1).normal(0, 1e-4, int(seconds * RATE))
    for s in starts:
        a = int(s * RATE)
        n = min(int(length * RATE), len(x) - a)
        x[a:a + n] += 0.1 * np.sin(2 * np.pi * 440 * np.arange(n) / RATE)
    return x


class NoteShiftTest(unittest.TestCase):
    def test_more_matches_at_a_far_shift_do_not_win(self):
        # 10 音のうち最初の 1 音が聞こえず、曲の後に 2 つの音が続く。1 音ずらした候補は 10 個、正しい候補は 9 個を割り当てる
        nominal = [0.5 + SPACING * i for i in range(10)]
        x = recording([0.7 + 0.5 + SPACING * i for i in range(1, 12)], 0.5, 50)
        notes = mf.hw_notes_at(x, RATE, nominal)
        self.assertIsNone(notes[0])
        for t, note in zip(nominal[1:], notes[1:]):
            self.assertAlmostEqual(note[0], t + 0.7, delta=0.003)

    def test_drawing_without_shift(self):
        nominal = [0.5 + SPACING * i for i in range(6)]
        notes = mf.hw_notes_at(recording(nominal, 0.5, 26), RATE, nominal)
        for t, note in zip(nominal, notes):
            self.assertAlmostEqual(note[0], t, delta=0.003)


class RateTableTest(unittest.TestCase):
    def test_folder_is_made(self):
        class Pool:
            def map(self, fn, engines, parts):
                return [[-1.0] * len(p) for p in parts]

        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / "not" / "yet" / "table.json"
            with mock.patch.object(mf, "_pool", Pool()):
                table = mf.rate_table("engine", cache)
            self.assertEqual(len(json.loads(cache.read_text(encoding="utf-8"))), len(table))


if __name__ == "__main__":
    unittest.main()
