"""pairdiff の「差が残る」の判定の試験。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for d in ("estimate", "analysis", "harness"):
    sys.path.insert(0, str(ROOT / d))
import pairdiff as p  # noqa: E402


def judged(length, places):
    """高さ 2 つ × 区間 2 つの (差, 雑音)（dB）から、差が残るとされた所の数"""
    now = np.array(places, dtype=float).reshape(2, 2, 2)
    patch = SimpleNamespace(now=now, blocks=[0, 1], length=length, data={b: (None,) * 5 + (10,) for b in (0, 1)})
    return p.summary("x", 1, patch)[1]


class JudgeTest(unittest.TestCase):
    QUIET = (-30.0, -30.0)

    def test_short_and_long_notes_have_their_own_limit(self):
        # 雑音 -30dB の上に +9dB: 短い音では偶然の範囲、長い音では差
        rows = [self.QUIET, (-21.0, -30.0), self.QUIET, self.QUIET]
        self.assertEqual(judged("S", rows), 0)
        self.assertEqual(judged("L", rows), 1)

    def test_the_long_note_limit_is_between_seven_and_eight(self):
        rows = [self.QUIET, (-22.3, -30.0), self.QUIET, self.QUIET]
        self.assertEqual(judged("L", rows), 1)
        rows = [self.QUIET, (-22.7, -30.0), self.QUIET, self.QUIET]
        self.assertEqual(judged("L", rows), 0)

    def test_clear_difference_is_found_in_both(self):
        rows = [self.QUIET, (-19.0, -30.0), self.QUIET, (-18.0, -30.0)]
        self.assertEqual(judged("S", rows), 2)
        self.assertEqual(judged("L", rows), 2)

    def test_very_low_noise_does_not_make_a_faint_difference_count(self):
        # 雑音 -60dB の上に +30dB でも、差は -30dB で、下限の -35dB からは +5dB
        rows = [self.QUIET, (-30.0, -60.0), self.QUIET, self.QUIET]
        self.assertEqual(judged("S", rows), 0)
        self.assertEqual(judged("L", rows), 0)


class OrderTest(unittest.TestCase):
    def test_each_side_goes_first_in_half_of_the_pairs(self):
        values = {str(k): [[0] * 8, []] for k in (1, 2, 3)}
        with mock.patch.object(p.ri, "smallest", lambda v: (dict(p.MARK), [])):
            for pairs, length in ((4, "L"), (10, "S")):
                _, plan = p.song(values, [1, 2, 3], [1, 3, 5, 7], pairs, length)
                first = {}
                for k, b, rom, i, t in plan:
                    if k:
                        first.setdefault((k, b), {}).setdefault(i, []).append((t, rom))
                self.assertEqual(len(first), 12)
                for key, v in first.items():
                    self.assertEqual(sum(min(q)[1] for q in v.values()), pairs // 2, key)


if __name__ == "__main__":
    unittest.main()
