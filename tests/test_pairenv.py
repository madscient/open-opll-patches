"""pairenv（pairdiff.py env・limit）の試験。実チップも模型も使わない。"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for d in ("estimate", "analysis", "harness"):
    sys.path.insert(0, str(ROOT / d))
import modelhead as mh  # noqa: E402
import pairdiff as p  # noqa: E402
import pairenv as pe  # noqa: E402


def pairs(boost_db, count=12, seed=1):
    """1kHz の音（頭 3ms で立ち上がり、ゆっくり下がる）の対。内蔵音色の側だけ、キーオンから 20〜40ms を boost_db 大きくする。対ごとに数標本ずらし、小さな雑音を足す"""
    rng = np.random.default_rng(seed)
    n = int((p.PRE + p.TAKES["S"][2][-1]) * mh.RATE) + p.SEARCH
    t = np.arange(n) / mh.RATE - p.PRE
    env = np.clip(t / 0.003, 0, 1) * np.exp(-np.maximum(t, 0) / 0.3)
    tone = 0.1 * env * np.sin(2 * np.pi * 1000 * t)
    gain = np.where((t >= 0.020) & (t < 0.040), 10 ** (boost_db / 20), 1.0)
    out = []
    for _ in range(count):
        s = int(rng.integers(-20, 21))
        noise = lambda: 1e-4 * rng.standard_normal(n)     # noqa: E731
        out.append((np.roll(tone * gain, s) + noise(), np.roll(tone, s) + noise()))
    return out


def window(mean, a, b):
    E = pe.EDGES["S"]
    return mean[int(np.flatnonzero(np.isclose(E, a))[0]):int(np.flatnonzero(np.isclose(E, b))[0])]


class EnvTest(unittest.TestCase):
    def test_a_small_change_of_the_envelope_is_found_where_it_is(self):
        mean, err, level, used = pe.ratios(pairs(0.5), "S")
        self.assertEqual(used, 12)
        self.assertTrue(np.all(np.abs(window(mean, 0.022, 0.033) - 0.5) < 0.05), window(mean, 0.022, 0.033))
        self.assertTrue(np.all(np.abs(window(mean, 0.051, 0.155)) < 0.02))
        self.assertGreater(pe.score([(mean, err, level, used)], "S")[0], 100)

    def test_the_same_sound_scores_near_one(self):
        rows = [pe.ratios(pairs(0.0, seed=s), "S") for s in (2, 3, 4)]
        self.assertLess(pe.score(rows, "S")[0], 3)


def chip(name, short, long):
    return {"chip": name, "S": {str(k): v for k, v in enumerate(short, 1)}, "L": {str(k): v for k, v in enumerate(long, 1)}}


class ChooseTest(unittest.TestCase):
    def test_the_smallest_pair_of_lines_that_every_chip_passes(self):
        quiet = [[0.0] * pe.FLIPS] * 19
        # 20 音色のうち 1 音色（5%）が、短い音で 9.2dB、長い音で 7.2dB まで偶然に出る
        a = chip("a", quiet + [[9.2] * pe.FLIPS], quiet + [[0.0] * pe.FLIPS])
        b = chip("b", quiet + [[0.0] * pe.FLIPS], quiet + [[7.2] * pe.FLIPS])
        S, L, worst = pe.choose([a, b], log=lambda q: None)
        # どちらも 5% までは許すので、両方の線をいちばん下（8・6）に置ける
        self.assertEqual((S, L), (8.0, 6.0))
        c = chip("c", quiet[:9] + [[9.2] * pe.FLIPS], quiet[:9] + [[7.2] * pe.FLIPS])
        S, L, worst = pe.choose([a, b, c], log=lambda q: None)
        # c は 10 音色のうち 1 つ（10%）なので、短い音 9.5・長い音 7.5 まで上げる
        self.assertEqual((S, L), (9.5, 7.5))
        self.assertLessEqual(worst, pe.RATE)


if __name__ == "__main__":
    unittest.main()
