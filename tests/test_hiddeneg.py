"""hiddeneg.py の読みと判定を、作った波形と手で書いた点で確かめる。台も模型も使わない"""
import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "estimate"))
import hiddeneg as h  # noqa: E402

RATE = 48000
# 傾き（dB/秒）は、ユーザー音色を模型で描いて測った値（modfit.rate_table の出力）
MEASURED = {(1, 0, 2): 2.869, (1, 1, 6): 23.270, (2, 0, 4): 6.964, (3, 1, 4): 46.530, (4, 0, 2): 23.272, (5, 1, 6): 372.599, (7, 0, 4): 223.835}


def note(index, amp=0.05, f0=560.0, noise=0.0):
    """変調の指数 index（ラジアン）、キャリアの 4 倍のモジュレータの音"""
    t = np.arange(int(0.08 * RATE)) / RATE
    return amp * np.sin(2 * np.pi * f0 * t + index * np.sin(2 * np.pi * 4 * f0 * t)) + np.random.default_rng(1).normal(0, noise or 1e-9, len(t))


def take(block, rate, start, stop=None, hold=0.0, top="sustain", key="sustain", floor=48.0):
    """rate（dB/秒）で下がり、stop（dB）に着いたら hold で下がる音の、1 回分の点"""
    fall = []
    for sec in h.DEPTHS:
        free = stop is None or stop < start
        down = rate * sec if free or rate * sec < stop - start else stop - start + hold * (sec - (stop - start) / rate)
        going = free or rate * sec < stop - start
        fall.append([sec, down, max(0.0, floor - start - down) if going else 0.0, h.PRIME])
    return block, {"top": top, "key": key, "fall": fall}


def candidates(takes, part):
    return [(dr, kr, sl, rr) for dr in range(16) for kr in (0, 1) for sl in range(16) for rr in range(16) if h.agree(takes, part, dr, kr, sl, rr)]


class Reading(unittest.TestCase):
    def test_slopes_match_what_was_measured(self):
        for (dr, kr, block), v in MEASURED.items():
            self.assertAlmostEqual(h.slopes(block)[dr, kr] / v, 1.0, delta=0.02)

    def test_lines_give_index_and_level(self):
        for index in (0.05, 0.2, 0.6, 1.2):
            level, m = h.lines(note(index), RATE, 0.005, 560.0)
            self.assertAlmostEqual(level, 20 * np.log10(0.05), delta=0.1)
            self.assertAlmostEqual(m, 20 * np.log10(index), delta=0.2)

    def test_deep_modulation_folds_but_moves_the_carrier(self):
        """指数 3.2 は浅い指数と同じ比に見える。それが無くなれば、見かけの指数が動かなくてもキャリアの大きさが動く"""
        deep = h.lines(note(3.2), RATE, 0.005, 560.0)
        gone = h.lines(note(10 ** (deep[1] / 20)), RATE, 0.005, 560.0)
        self.assertAlmostEqual(deep[1], gone[1], delta=0.2)
        self.assertGreater(abs(deep[0] - gone[0]), h.DROPPED)

    def test_stage_needs_room_to_fall(self):
        self.assertEqual(h.mark("M", 13.0, 19.0), "decay")
        self.assertEqual(h.mark("M", 13.0, 0.1), "sustain")
        self.assertIsNone(h.mark("M", 28.0, 0.1))
        self.assertIsNone(h.mark("C", 45.0, 11.0))


class Decision(unittest.TestCase):
    def test_level_already_passed_does_not_stop_the_fall(self):
        table = h.slopes(4)
        self.assertEqual(h.expected(4, 0, 0, 0, table, 13.4, 0.6)[1], "decay")
        self.assertEqual(h.expected(4, 0, 4, 0, table, 13.4, 0.6), (0.0, "sustain"))
        down, stage = h.expected(4, 0, 7, 0, table, 13.4, 0.6)
        self.assertEqual(stage, "sustain")
        self.assertAlmostEqual(down, 7.6)

    def test_rate_behind_sustain_level_zero(self):
        """SL 0 の裏の DR 4・KSR 0。傾き 27.9 と 23.3 dB/秒は DR 4 のブロック 4 と 2"""
        found = candidates([take(4, 27.95, 13.4), take(2, 23.29, 11.2)], "C")
        self.assertEqual({c[:3] for c in found}, {(4, 0, 0)})

    def test_rate_zero_is_not_level_zero(self):
        """動かないのは同じでも、持続の段なら SL 0、減衰の段なら DR 0"""
        still = candidates([take(4, 0.0, 13.4), take(2, 0.0, 11.2)], "C")
        self.assertEqual({c[0] for c in still}, {0})
        self.assertEqual({c[2] for c in still}, {0})
        falling = candidates([take(4, 0.0, 13.4, top="decay", key="decay"), take(2, 0.0, 11.2, top="decay", key="decay")], "C")
        self.assertEqual({c[0] for c in falling}, {0})
        self.assertNotIn(0, {c[2] for c in falling})

    def test_level_reached_below_the_start(self):
        """SL 7（21dB）で止まる DR 5。始めの深さが違う回でも同じ所で止まる"""
        found = candidates([take(4, 55.9, 13.4, 21.0, top="decay"), take(2, 46.6, 11.2, 21.0, top="decay")], "M")
        self.assertEqual({c[:3] for c in found}, {(5, 0, 7)})

    def test_fast_rate_is_told_from_the_next_one(self):
        """DR 9・KSR 0（ブロック 1 で 596dB/秒、4 で 894dB/秒）の点に、隣の DR も KSR 1 も合わない"""
        rows = [(low, 8.4, sec, min(rate * sec, 17.6), 17.6) for low, rate in ((1, 596.2), (4, 894.3)) for sec in h.FAST]
        right = h.fast_cost(rows, 9, 0, 0, 0)
        for other in ((8, 0), (8, 1), (9, 1), (10, 0)):
            self.assertGreater(h.fast_cost(rows, *other, 0, 0), right + 0.3)

    def test_edge_reads_speed_from_the_same_gap(self):
        """物差しから出した間（1ms の指定が 0.8ms）で割るので、書き込みの遅れが入っても速さが出る"""
        falls = {0.001: [7.5, 7.7, 7.8], 0.0015: [35.0, 36.0, 37.0]}
        self.assertAlmostEqual(h.edge_speed(falls, {0.001: 0.0008, 0.0015: 0.0013}, "M"), 7.7 / 0.0008)
        self.assertIsNone(h.edge_speed({0.0015: [35.0, 36.0]}, {0.0015: 0.0013}, "M"))

    def test_rank_works_beyond_the_readable_depth(self):
        """どちらも底に着いた点は同じ、片方だけ着いた点は深いと数える"""
        self.assertEqual(h.above([23.0, 23.2], [23.1, 23.0]), 0.5)
        self.assertEqual(h.above([23.0, 23.2], [17.0, 19.0]), 1.0)
        self.assertEqual(h.above([17.0], [23.0, 23.0]), 0.0)

    def test_built_in_voices_of_a_model_are_refused(self):
        args = argparse.Namespace(port="MODEL:OPLL", device="0", out="none.wav", block=4, seed=1)
        with self.assertRaises(SystemExit):
            h.record({1: 1}, h.rom_notes({1: 15}), args)


class Attack(unittest.TestCase):
    """上がり方の比べ。点は録音の読み（ミリ秒: dB）で、速さの式からは作っていない"""
    # 物差し: 模型で録った、AR と KSR の分かっているユーザー音色。的の間のキーは 0（KSR が効かない）と 7
    REFS = {("M", 0, 8, 0): {1: 18.0, 2: 18.0, 4: 18.0, 8: 7.7, 16: 0.0}, ("M", 7, 8, 0): {1: 18.0, 2: 18.0, 4: 16.3, 8: 3.7, 16: 0.0}, ("M", 7, 8, 1): {1: 18.0, 2: 9.0, 4: 0.7, 8: 0.0, 16: 0.0},
            ("M", 0, 10, 0): {1: 17.8, 2: 6.8, 4: 0.0, 8: 0.0, 16: 0.0}, ("M", 7, 10, 0): {1: 15.0, 2: 3.9, 4: 0.0, 8: 0.0, 16: 0.0}, ("M", 7, 10, 1): {1: 0.2, 2: 0.0, 4: 0.0, 8: 0.0, 16: 0.0},
            ("M", 0, 14, 0): {1: 0.0, 2: 0.0, 4: 0.0, 8: 0.0, 16: 0.0}, ("M", 7, 14, 0): {1: 0.0, 2: 0.0, 4: 0.0, 8: 0.0, 16: 0.0}, ("M", 7, 14, 1): {1: 18.0, 2: 18.0, 4: 18.0, 8: 18.0, 16: 18.0},
            ("M", 0, 15, 0): {1: 18.0, 2: 18.0, 4: 18.0, 8: 18.0, 16: 18.0}, ("M", 7, 15, 0): {1: 18.0, 2: 18.0, 4: 18.0, 8: 18.0, 16: 18.0}, ("M", 7, 15, 1): {1: 18.0, 2: 18.0, 4: 18.0, 8: 18.0, 16: 18.0}}

    def best(self, low, high, refs=None):
        refs = refs or self.REFS
        cost = {(ar, kr): h.attack_cost({0: low, 7: high}, refs, "M", ar, kr) for ar in sorted({r[2] for r in refs}) for kr in (0, 1)}
        least = min(cost.values())
        return {c for c, v in cost.items() if v < least + 0.05}

    def test_fall_after_the_top_is_not_a_slow_rise(self):
        """速い DR を持つ音は、上がりきった後に下がる。長い点の深さをそのまま比べると、一度も上がらない音に近く見える"""
        refs = {k: v | {s: v[16] for s in (32, 64, 128, 256)} for k, v in self.REFS.items()}
        low = {1: 18.0, 2: 7.0, 4: 0.2, 8: 1.5, 16: 3.4, 32: 8.5, 64: 17.6, 128: 18.0, 256: 17.9}
        high = {1: 0.2, 2: 0.9, 4: 3.0, 8: 7.1, 16: 15.0, 32: 18.0, 64: 18.0, 128: 18.0, 256: 18.0}
        self.assertEqual(self.best(low, high, refs), {(10, 1)})

    def test_scaling_shows_on_the_high_key(self):
        self.assertEqual(self.best({1: 18.0, 2: 7.9, 4: 0.0, 8: 0.0, 16: 0.0}, {1: 16.2, 2: 3.8, 4: 0.0, 8: 0.0, 16: 0.0}), {(10, 0)})

    def test_a_voice_that_never_rises_is_fifteen(self):
        """AR 15 はキーオンの時にだけ上がる。どの長さでも底のままの音を、上がりの遅い音と取り違えない"""
        still = {s: 18.0 for s in (1, 2, 4, 8, 16)}
        self.assertEqual(self.best(still, still), {(15, 0), (15, 1)})

    def test_a_voice_that_stops_rising_only_on_the_high_key_is_fourteen(self):
        """AR 14・KSR 1 は、高い音でだけ速さが上限に着いて、AR 15 と同じ動きになる"""
        self.assertEqual(self.best({s: 0.0 for s in (1, 2, 4, 8, 16)}, {s: 18.0 for s in (1, 2, 4, 8, 16)}), {(14, 1)})

    def test_two_equal_depths_are_not_a_top(self):
        """実チップで、0 と 1ms の指定が同じ深さになった AR 11・KSR 1 の音。上がりきった後と見ると、速い AR のどれとも合ってしまう"""
        refs = {("M", 0, 11, 0): {0: 10.5, 1: 6.5}, ("M", 7, 11, 0): {0: 10.8, 1: 3.9}, ("M", 7, 11, 1): {0: 0.0, 1: 0.0},
                ("M", 0, 12, 0): {0: 0.9, 1: 0.0}, ("M", 7, 12, 0): {0: 0.0, 1: 0.0}, ("M", 7, 12, 1): {0: 0.0, 1: 0.0}}
        self.assertEqual(self.best({0: 7.79, 1: 7.81}, {0: 0.0, 1: 0.0}, refs), {(11, 1)})


class Sustain(unittest.TestCase):
    """持続の段に置いた音（hold）と、深い SL の読み（deep）"""

    def notes(self, kind, drs, target=6):
        """1 音だけの曲の、書き込みの番号からレジスタと値を引ける形"""
        with mock.patch.object(h.mf, "write_events", lambda events, end: events):
            events, plan, _, at, where = h.build({"x": target}, [("x", kind, drs, 0.04, 0.2)], 4, 1)
        return [events[i][1:] for i in where], [events[i][0] / h.mf.R for i in where], plan[0]

    def test_rate_while_held(self):
        """実際に測った点（ブロック 2、RR 4・KSR 0）。隣の RR 3 と 5 には合わない"""
        rows = [(0.02, 0.4, 0, 0), (0.06, 1.5, 0, 0), (0.2, 4.5, 0, 0), (0.6, 13.6, 0, 0)]
        self.assertEqual({c[0] for c in h.fit(rows, h.slopes(2), h.CAP["M"]) if c[1] == 0}, {4})

    def test_the_voice_before_the_switch_is_held(self):
        """読む演算子は SL 4 で止まり、持続の段で下がらない。もう片方は、C を読むときは黙り、M を読むときは 0dB にいる"""
        for kind in ("hold C", "hold M s", "hold M d"):
            v, part = h.holding(kind), kind.split()[1]
            self.assertEqual((v[part + ".DR"], v[part + ".SL"], v[part + ".EG"]), (15, 4, 1), kind)
        self.assertEqual((h.holding("hold C")["M.DR"], h.holding("hold C")["M.SL"]), (15, 15))
        self.assertEqual(h.holding("hold M s")["C.SL"], 0)
        self.assertEqual((h.holding("hold M d")["C.DR"], h.holding("hold M d")["C.SL"]), (0, 15))

    def test_the_switch_is_one_write_for_a_built_in_voice(self):
        for kind, drs in (("hold M s", None), ("deep M", (0, 6))):
            writes, times, row = self.notes(kind, drs)
            self.assertEqual(writes[row["into"][0]], (0x30, 0x60), kind)
            self.assertEqual(row["into"][0], row["into"][1], kind)
            self.assertEqual(writes[row["back"][1]], (0x30, 0x00), kind)
            self.assertAlmostEqual(times[row["back"][1]] - times[row["into"][0]], 0.2, delta=1e-3)

    def test_deep_mark_lets_only_the_held_stage_fall(self):
        """印は EGT を 0 にする 1 回の書き込み。減衰の段は DR 0 で止まったままになる"""
        writes, _, row = self.notes("deep C", (6, 15))
        reader = h.op.encode(h.DEEP)
        self.assertEqual(writes[row["c"]], (1, reader[1] & 0xDF))
        self.assertEqual(writes[row["m"]], (0, reader[0] & 0xDF))
        self.assertTrue(reader[0] & 0x20 and reader[1] & 0x20)
        self.assertEqual((reader[4] & 15, reader[5] & 15), (0, 0))
        self.assertEqual((reader[6] & 15, reader[7] & 15), (9, 9))

    def deep(self, stops, dr=2):
        voice = {"C.DR": dr, "C.KR": 0}
        rows = [(d, 0.02, d in stops) for d in range(18, 45)]
        cost = {sl: h.deep_cost(rows, "C", voice, sl, h.slopes(4))[0] for sl in range(16)}
        return {sl for sl, bad in cost.items() if bad == min(cost.values())}

    def test_level_from_the_depths_that_stop(self):
        """39〜41dB で止まれば SL 13（39dB から 3dB の段）。どこでも止まらなければ SL 15 か、18dB から始めた時に通り過ぎている浅い SL"""
        self.assertEqual(self.deep({39, 40, 41}), {13})
        self.assertEqual(self.deep({42, 43, 44}), {14})
        self.assertEqual(self.deep(set()), {0, 1, 2, 3, 4, 5, 15})

    def test_the_reader_stops_what_the_voice_drove_to_its_own_level(self):
        """SL 7・DR 8 の的。測った傾き（DR 7 で 224dB/秒）の 2 倍なので、20ms で 9dB 下がる。37.5dB から替えた音は 46dB に着いて読み取りの SL 15 で止まり、41dB からは 50dB まで通り過ぎて止まらない"""
        voice = {"C.DR": 8, "C.KR": 0}
        cost = lambda rows: h.deep_cost(rows, "C", voice, 7, h.slopes(4))
        self.assertEqual(cost([(37.5, 0.02, True), (41.0, 0.02, False), (28.0, 0.02, False)]), (0, 3))
        self.assertEqual(cost([(37.5, 0.02, False), (41.0, 0.02, True)]), (2, 2))

    def test_levels_the_switch_never_met_stay_open(self):
        """SL 0〜13 の段の中で替えて、どこでも止まらなかった DR 0 の演算子"""
        self.assertEqual(h.untouched([3 * sl + 1.5 for sl in range(14)]), [14, 15])
        # 段の境目で替えた音は、どちらの段に入ったか分からない
        self.assertEqual(h.untouched([3 * sl + 1.5 for sl in range(13)] + [39.1]), [13, 14, 15])

    def test_notes_at_the_border_do_not_decide(self):
        """境目の音は、替える時刻の揺れでどちらにも転ぶ"""
        for stops in ({39, 40, 41, 42}, {40, 41}):
            rows = [(d, 0.02, d in stops) for d in range(18, 45)]
            self.assertEqual(h.deep_cost(rows, "C", {"C.DR": 2, "C.KR": 0}, 13, h.slopes(4))[0], 0)


class Chain(unittest.TestCase):
    """all が、どの演算子にどの読みを回すか"""

    def run_all(self, found, **answers):
        """found は {演算子: rom で残る (DR, KSR, SL, 持続の段の速さ)}、answers は後の読みの答え。(回した読み, まとめた答え)"""
        calls = {}

        def step(argv):
            opts = dict(zip(argv[1::2], argv[2::2]))
            names = opts["--patches"].split(",")
            calls[argv[0]] = names
            if argv[0] == "deep":
                calls["known"] = json.loads(Path(opts["--values"]).read_text(encoding="utf-8"))
            ops = {n: answers.get(argv[0], {}).get(n, {"near": [], "SL": [], "DR": [], "ok": [], "stays": []}) for n in names}
            doc = {"block": int(opts["--block"]), "ops": {k + p: k + p for k in names for p in "CM"}} if argv[0] == "rom" else {"ops": ops}
            Path(opts["--json"]).write_text(json.dumps(doc), encoding="utf-8")

        agree = lambda takes, part, *c: c in found[takes[0][1]]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(h, "main", step), mock.patch.object(h, "agree", agree), contextlib.redirect_stdout(io.StringIO()):
            args = SimpleNamespace(out=d, patches=",".join(sorted({n[:-1] for n in found})), port="P", device="D", reuse_only=False, json=str(Path(d) / "out.json"))
            h.read_all(args)
            return calls, json.loads(Path(args.json).read_text(encoding="utf-8"))["ops"]

    def test_each_open_field_goes_to_its_own_reading(self):
        done = [(5, 0, 4, 2)]
        found = {"1C": done, "1M": [(dr, 0, 3, 0) for dr in range(9, 16)],
                 "2C": [(0, 0, sl, 0) for sl in range(16)], "2M": [(0, 0, sl, 0) for sl in range(16)],
                 "3C": [(4, 1, sl, 7) for sl in range(8, 16)], "3M": [(5, 0, 4, r) for r in range(3)]}
        calls, out = self.run_all(found, fast={"1M": {"near": [[13, 0], [14, 0]], "SL": [3]}}, edge={"1M": {"DR": [14]}},
                                  sl={"2C": {"stays": [10.0], "SL": [3]}, "2M": {"stays": [], "SL": [14, 15]}}, deep={"2M": {"SL": [15]}, "3C": {"SL": [9]}},
                                  hold={"3M": {"ok": [[2, 0]]}}, attack={n: {"near": [[12, 0]]} for n in found})
        self.assertEqual({k: calls[k] for k in ("fast", "edge", "sl", "deep", "hold")},
                         {"fast": ["1M"], "edge": ["1M"], "sl": ["2C", "2M"], "deep": ["2M", "3C"], "hold": ["3M"]})
        self.assertEqual(sorted(calls["attack"]), sorted(found))
        self.assertEqual(calls["known"], {"2": {"M.DR": 0, "M.KR": 0, "M.SL": 0}, "3": {"C.DR": 4, "C.KR": 1, "C.SL": 8}})
        self.assertEqual((out["1M"]["fast"], out["1M"]["edge"], out["2C"]["sl"], out["2M"]["deep"], out["3M"]["hold"]), ([[[13, 0], [14, 0]], [3]], [14], [3], [15], [[2, 0]]))
        self.assertEqual({w: v for w, v in out["1C"].items() if v is not None}, {"rom": [[5, 0, 4, 2]], "attack": [[12, 0]]})

    def test_a_level_that_is_shallow_or_deep_goes_to_deep(self):
        """rom が「1 か 2 か 7 以上」と出した演算子。DR が決まっていないと deep の深さが出ないので、そのときは回さない"""
        split = (1, 2, *range(7, 16))
        found = {"1C": [(2, 0, sl, 4) for sl in split], "1M": [(dr, 0, sl, 4) for dr in (8, 9) for sl in split], "2C": [(2, 0, sl, 4) for sl in (1, 2)], "2M": [(2, 0, 3, 4)]}
        calls, out = self.run_all(found, deep={"1C": {"SL": [0, 1, 2, 3, 4, 5, 15]}}, fast={"1M": {"near": [[8, 0]], "SL": [1]}})
        self.assertEqual(calls["deep"], ["1C"])
        self.assertEqual(out["1C"]["deep"], [0, 1, 2, 3, 4, 5, 15])

    def test_a_voice_that_fits_nothing_has_no_answer(self):
        calls, out = self.run_all({"1C": [], "1M": [(5, 0, 4, 2)]})
        self.assertEqual(set(calls), {"rom", "attack"})
        self.assertIsNone(out["1C"]["rom"])


if __name__ == "__main__":
    unittest.main()
