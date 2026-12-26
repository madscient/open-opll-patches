"""pairdiff.register（録音の平均と模型の揃え）の試験。実チップも模型も使わない。"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for d in ("estimate", "analysis", "harness"):
    sys.path.insert(0, str(ROOT / d))
import modelhead as mh  # noqa: E402
import pairdiff as p  # noqa: E402

N = int(0.2 * mh.RATE)
T = np.arange(N) / mh.RATE
PERIOD = mh.RATE / 880.0
WIN = np.ones(N)


def tone(attack):
    """880Hz の音。attack 秒で立ち上がり、ゆっくり下がる。attack が 0 なら始めから一定の大きさ"""
    env = np.ones(N) if attack == 0 else np.clip(T / attack, 0, 1) * np.exp(-T / 0.5)
    return env * np.sin(2 * np.pi * 880 * T)


class RegisterTest(unittest.TestCase):
    def test_finds_the_right_period_when_the_envelope_moves(self):
        model = tone(0.010)
        for delay in (2 * PERIOD + 0.3, -3 * PERIOD + 1.7, 0.4):
            rec = p.shift(model, delay)
            self.assertAlmostEqual(p.register(rec, model, PERIOD, WIN), delay, delta=0.3)

    def test_waveform_alone_would_take_the_wrong_period(self):
        # 試験の意味の確かめ: エンベロープを見ずに、±SEARCH の中で波形の相関が最大の所を取ると、2 周期ずれを外す
        model = tone(0.010)
        rec = p.shift(model, 2 * PERIOD + 0.3)
        c = [np.dot(rec, p.shift(model, s)) for s in np.arange(-p.SEARCH, p.SEARCH)]
        self.assertGreater(abs(np.arange(-p.SEARCH, p.SEARCH)[int(np.argmax(c))] - (2 * PERIOD + 0.3)), PERIOD / 2)

    def test_a_steady_tone_keeps_the_nearest_period(self):
        model = tone(0)
        rec = p.shift(model, 0.4)
        self.assertAlmostEqual(p.register(rec, model, PERIOD, WIN), 0.4, delta=0.3)


if __name__ == "__main__":
    unittest.main()
