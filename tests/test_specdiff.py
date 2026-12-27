"""estimate/specdiff.py の試験。変調の深さだけの違う 2 音を作り、大きさの比では見えない違いを見つけるかを見る。"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for d in ("estimate", "analysis", "harness"):
    sys.path.insert(0, str(ROOT / d))
import modelhead as mh  # noqa: E402
import pairdiff as p  # noqa: E402
import specdiff as sd  # noqa: E402


def pairs(depth, seed):
    """(深さ 1 の音, 深さ depth の音) の 8 対。音ごとに始まりの時刻が 1ms まで揺れ、小さな雑音が乗る"""
    rng = np.random.default_rng(seed)
    t = np.arange(round((p.PRE + 0.25) * mh.RATE)) / mh.RATE

    def note(m):
        s = 2 * np.pi * 440 * (t + rng.random() * 0.001)
        return np.sin(s + m * np.sin(2 * s)) + rng.normal(0, 0.02, len(t))

    return [(note(1.0), note(depth)) for _ in range(8)]


class SpectrumTest(unittest.TestCase):
    def over(self, depth, seed):
        diff, noise, at, n = sd.compare(pairs(depth, seed), "S")
        self.assertEqual((len(diff), len(at)), (17, 17))
        self.assertGreaterEqual(n, 6)
        return diff - noise

    def test_another_modulation_depth_stands_out_of_the_noise(self):
        self.assertGreater(self.over(1.3, 1).min(), 15)

    def test_the_same_voice_stays_near_the_noise(self):
        for seed in range(2, 6):
            self.assertLess(self.over(1.0, seed).max(), 8)


if __name__ == "__main__":
    unittest.main()
