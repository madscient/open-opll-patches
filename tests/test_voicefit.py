"""voicefit の振り方の試験。録って比べる measure を、欄の値から点を付ける作り物に差し替える。"""
import contextlib
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for d in ("estimate", "analysis", "harness"):
    sys.path.insert(0, str(ROOT / d))
import modelhead  # noqa: E402
import opllpatch as op  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402
import voicefit as f  # noqa: E402

VOICE = dict({n: 0 for n in op.FIELDS}, **{"M.AR": 12, "M.DR": 8, "C.AR": 12, "C.DR": 8})


@contextlib.contextmanager
def scored(cost, longest=10 ** 6):
    """measure を、音色ごとに cost を返すものに替える。音色の数が longest を越えたら、曲が長すぎるときと同じに止まる"""
    def measure(target, voices, *a, **kw):
        if len(voices) > longest:
            raise f.SongTooLong(f"{len(voices)} voices")
        points = np.array([[float(cost(v))] for v in voices])

        def line(v):
            return f"{points[v][0]:+.1f}"
        line.points = points
        return points[:, 0], line, {}
    with mock.patch.object(f, "measure", measure), mock.patch.object(f, "fitting_repeat", lambda t, v, b, repeat, *a: repeat, create=True):
        yield


def fitted(cost, free, blocks=(4,), **kw):
    values = {"1": dict(VOICE, **{m: list(range(op.size(m))) for m in free})}
    with scored(cost, **kw):
        return f.fit(values, 1, dict(VOICE), 1, set(free), "MODEL:X", "CHIP", "x", list(blocks), 1, 1, lambda s: None)


def sharp(true, blocks):
    """1 段以上違うブロックは、どれだけ違っても +70 になる音（録音の雑音が無い模型の形）。ブロックごとに、TL と KSL の減りの和が true と同じなら合う"""
    def point(v, b):
        d = abs(v["M.TL"] + f.ksl_steps(v["M.KSL"], b) - true["M.TL"] - f.ksl_steps(true["M.KSL"], b))
        return -3 if d == 0 else 60 * d if d < 1 else 70 + abs(v["M.TL"] - 24) / 10
    return lambda v: np.mean([point(v, b) for b in blocks])


class RangeTest(unittest.TestCase):
    def test_the_level_after_a_fast_decay_does_not_hide_the_true_pair(self):
        # 頭の数 ms を除いて TL + 4 × SL だけが効く音。SL 0 のままの粗い段では TL 8 が最良で、SL 1・TL 3 はその ±4 の外
        r = fitted(lambda v: 40 * abs(v["M.TL"] + 4 * v["M.SL"] - 7) + 20 * abs(v["M.SL"] - 1), ["M.SL", "M.TL"])
        self.assertEqual((r["voice"]["M.SL"], r["voice"]["M.TL"]), (1, 3))

    def test_the_range_follows_a_value_that_moved_to_its_end(self):
        # EG が決まると TL の最良が 8 から 13 に動く。粗い段の幅は 4〜12
        r = fitted(lambda v: 300 * (v["M.EG"] == 0) + 50 * abs(v["M.TL"] - 8 - 5 * v["M.EG"]), ["M.EG", "M.TL"])
        self.assertEqual((r["voice"]["M.EG"], r["voice"]["M.TL"]), (1, 13))

    def test_a_match_in_one_block_leads_to_the_match_in_all(self):
        # VRC7 の 9 の形。KSL 2・TL 24 は、ブロック 4 だけで KSL 0・TL 37 と同じ音。粗い段は 24 で止まる
        for ksl, tl in ((0, 37), (1, 30), (3, 11)):
            r = fitted(sharp({"M.KSL": ksl, "M.TL": tl}, (2, 4, 6)), ["M.KSL", "M.TL"], blocks=(2, 4, 6))
            self.assertEqual((r["voice"]["M.KSL"], r["voice"]["M.TL"]), (ksl, tl))

    def test_the_old_range_stays_when_the_value_moves_to_its_end(self):
        # 粗い段は TL 4 で止まり、幅は 0〜8。EG が決まると 0 の端に動き、C.KSL が決まると 7 だけが合う（5〜8 は 0〜4 からは見えない）
        def cost(v):
            if v["C.EG"] == 0:
                return 300 + abs(v["M.TL"] - 4)
            if v["C.KSL"] == 0:
                return 200 + abs(v["M.TL"])
            return 0 if v["M.TL"] == 7 else 100 + abs(v["M.TL"])
        with mock.patch.object(f, "GROUPS", [("C.EG",), ("M.TL",), ("C.KSL",)]):
            r = fitted(cost, ["C.EG", "C.KSL", "M.TL"])
        self.assertEqual((r["voice"]["C.KSL"], r["voice"]["M.TL"]), (1, 7))

    def test_the_first_and_last_level_are_not_taken_again(self):
        # 欄の端の値は、絞った幅の端でもあるが、その先は無い
        for tl in (0, 63):
            r = fitted(lambda v: 20 * abs(v["M.TL"] - tl), ["M.TL"])
            self.assertEqual(r["voice"]["M.TL"], tl)


class KslTest(unittest.TestCase):
    @unittest.skipUnless(modelhead.ENGINE.exists(), "the model DLL is not built")
    def test_the_steps_are_those_of_the_model(self):
        """M.KSL 2・3 の音は、減りの段だけ M.TL を上げた KSL 0 の音と、模型の標本が全部同じ。1 段ずらせば違う。
        KSL 1 は減りが段の半分になることがあり、同じになる TL が無いので、2 倍が KSL 2 と同じことだけを見る"""
        still = dict(f.mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0})

        def render(ksl, tl, b):
            song = f.mf.voice_song([dict(still, **{"M.KSL": ksl, "M.TL": tl})], 0.2, 0.1, blocks=[b])
            return vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), str(modelhead.ENGINE), "OPLL", rate=f.mf.RATE)[1]
        for b in (1, 2, 4, 6, 7):
            self.assertEqual(2 * f.ksl_steps(1, b), f.ksl_steps(2, b))
            for ksl in (2, 3):
                steps = f.ksl_steps(ksl, b)
                self.assertEqual(steps, int(steps))
                own = render(ksl, 0, b)
                self.assertEqual(own, render(0, int(steps), b), f"KSL {ksl}, block {b}")
                if steps < 32:
                    self.assertNotEqual(own, render(0, int(steps) + 1, b), f"KSL {ksl}, block {b}")


class LongSongTest(unittest.TestCase):
    def test_the_repeats_go_down_until_the_song_fits(self):
        # 1 音色 1 回が 10 秒。上限 1200 秒に 50 音色なら 2 回まで
        def song(target, voices, blocks, repeat, *a):
            return None, [(0, 4, 10.0 * len(voices) * repeat)]
        lines = []
        with mock.patch.object(f, "song", song):
            self.assertEqual(f.fitting_repeat(1, [VOICE] * 50, [4], 5, 1, lines.append), 2)
            self.assertEqual(len(lines), 1)
            self.assertEqual(f.fitting_repeat(1, [VOICE] * 10, [4], 5, 1, lines.append), 5)
            self.assertEqual(f.fitting_repeat(1, [VOICE] * 500, [4], 5, 1, lines.append), 1)
            self.assertEqual(len(lines), 2)

    def test_a_group_that_does_not_fit_leaves_the_others(self):
        # (C.DR, C.SL) の 256 音色だけが入らない
        r = fitted(lambda v: 50 * abs(v["M.EG"] - 1), ["M.EG", "C.DR", "C.SL"], longest=200)
        self.assertEqual(r["voice"]["M.EG"], 1)
        self.assertIn(["C.DR", "C.SL"], r["skipped"])
        self.assertNotIn(["M.EG"], r["skipped"])

    def test_nothing_that_fits_is_an_error(self):
        with self.assertRaises(f.SongTooLong):
            fitted(lambda v: 0, ["C.DR", "C.SL"], longest=10)


if __name__ == "__main__":
    unittest.main()
