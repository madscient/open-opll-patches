"""fitloop の流れの試験。道具を走らせる代わりに、結果の JSON を順に返す。"""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
for d in ("estimate", "analysis", "harness"):
    sys.path.insert(0, str(ROOT / d))
import fitloop as f  # noqa: E402

BASE = dict({n: 0 for n in f.op.FIELDS}, **{"M.AR": 12, "M.DR": 5, "M.TL": 20})


class LoopTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.calls = []
        quiet = mock.patch.object(f, "say", lambda k, t: None)
        quiet.start()
        self.addCleanup(quiet.stop)

    def settled(self, row, results, rounds=5):
        """results は道具の種類（fit・check・wide）ごとの、返す結果の並び。(合ったか, 最後の行)"""
        f.ri.write(self.dir / "V.json", {"1": row})
        bench = f.Bench(self.dir / "V.json", self.dir, "RE1:OPLL@1", "DUO")
        left = {w: list(rs) for w, rs in results.items()}

        def run(name, k, tool, *more):
            kind = name.rstrip("0123456789").rstrip("_").rstrip("0123456789")
            self.calls.append((kind, more))
            r = left[kind].pop(0)
            if r is None:
                return None
            path = self.dir / f"{name}.json"
            path.write_text(json.dumps(dict(r, patch=1)), encoding="utf-8")
            return path
        bench.run = run
        return f.settle(bench, 1, rounds), bench.row(1)

    def kinds(self):
        return [c[0] for c in self.calls]

    @staticmethod
    def check(over, spread=1.0):
        return {"over": over, "copies": [over, over + spread, over], "matches": over <= 1.5, "same": [], "moves": [], "voice": BASE}

    @staticmethod
    def wide(now, *moves):
        return {"now": now, "moves": [[None, None, now], *[list(m) for m in moves]]}

    def test_the_open_field_is_filled_and_checked(self):
        fit = {"over": 0.2, "voice": dict(BASE, **{"M.TL": 17}), "groups": [{"names": ["M.TL"], "ok": [[17], [18]], "over": 0.2}]}
        ok, row = self.settled(dict(BASE, **{"M.TL": None}), {"fit": [fit], "check": [self.check(0.4)]})
        self.assertTrue(ok)
        self.assertEqual((row["M.TL"], row["check"], self.kinds()), (17, 0.4, ["fit", "check"]))

    def test_a_fit_without_a_match_still_moves_on_from_where_it_stopped(self):
        fit = {"over": 9.0, "voice": dict(BASE, **{"M.TL": 17}), "groups": [{"names": ["M.TL"], "ok": [], "over": 9.0}]}
        ok, row = self.settled(dict(BASE, **{"M.TL": None}), {"fit": [fit], "check": [self.check(8.0), self.check(0.1)], "wide": [self.wide(8.0, ("C.SL", 3, 0.5), ("C.SL", 4, 6.0))]})
        self.assertTrue(ok)
        self.assertEqual((row["M.TL"], row["C.SL"], self.kinds()), (17, 3, ["fit", "check", "wide", "check"]))

    def test_only_the_best_field_changes(self):
        ok, row = self.settled(BASE, {"check": [self.check(8.0), self.check(0.1)], "wide": [self.wide(8.0, ("C.SL", 3, 2.0), ("M.FB", 4, 1.0))]})
        self.assertEqual((row["M.FB"], row["C.SL"]), (4, 0))

    def test_among_equal_gains_the_value_the_readings_left_goes_first(self):
        """VRC7 の 6 の C.SL。3 から上はどれも同じに合い、読みに残っていたのは 15 だけ"""
        fit = {"over": 0.1, "voice": dict(BASE, **{"C.SL": 2}), "groups": [{"names": ["C.SL"], "ok": [[2], [15]], "over": 0.1}]}
        moves = (("C.SL", 3, 0.0), ("C.SL", 9, 0.1), ("C.SL", 15, 0.4), ("C.SL", 1, 7.0))
        ok, row = self.settled(dict(BASE, **{"C.SL": [1, 2, 15]}), {"fit": [fit], "check": [self.check(8.0), self.check(0.1)], "wide": [self.wide(8.0, *moves)]})
        self.assertTrue(ok)
        self.assertEqual(row["C.SL"], 15)
        # 明らかに良い値が別にあれば、そちらを採る
        self.calls.clear()
        ok, row = self.settled(dict(BASE, **{"C.SL": [1, 2, 15]}), {"fit": [fit], "check": [self.check(8.0), self.check(0.1)], "wide": [self.wide(8.0, ("C.SL", 3, 0.0), ("C.SL", 15, 3.0))]})
        self.assertEqual(row["C.SL"], 3)

    def test_the_candidates_are_kept_for_the_next_start(self):
        f.ri.write(self.dir / "V.json", {"1": dict(BASE, **{"C.SL": [1, 15]})})
        bench = f.Bench(self.dir / "V.json", self.dir, "RE1:OPLL@1", "DUO")
        self.assertEqual(bench.listed(1), {"C.SL": [1, 15]})
        bench.update(1, {"C.SL": 1})
        self.assertEqual(bench.listed(1), {"C.SL": [1, 15]})

    def test_a_gain_inside_the_spread_of_the_copies_is_not_a_gain(self):
        """写し 3 つが 5dB 散った check。4dB 良い欄は替えず、widescan でいまの値が合うので check だけを録り直す"""
        ok, row = self.settled(BASE, {"check": [self.check(2.0, 5.0), self.check(0.4)], "wide": [self.wide(1.2, ("M.FB", 4, -2.8))]})
        self.assertTrue(ok)
        self.assertEqual((row["M.FB"], self.kinds()), (0, ["check", "wide", "check"]))

    def test_the_check_is_taken_again_only_once(self):
        fit = {"over": 0.2, "voice": BASE, "groups": [{"names": ["M.AR"], "ok": [[14]], "over": 0.2}, {"names": ["M.DR", "M.KR"], "ok": [[5, 0]], "over": 0.2}]}
        wide = self.wide(1.2, ("M.FB", 4, 1.1))
        ok, row = self.settled(BASE, {"check": [self.check(2.0), self.check(2.1), self.check(0.3)], "wide": [wide, wide], "fit": [fit]})
        self.assertTrue(ok)
        self.assertEqual(self.kinds(), ["check", "wide", "check", "wide", "fit", "check"])
        # 空けた欄は、替えた出発点から振る
        self.assertIn("M.AR=6", self.calls[4][1][-1])
        self.assertEqual(row["M.AR"], 14)

    def test_without_a_match_the_closest_round_stays(self):
        ok, row = self.settled(BASE, {"check": [self.check(9.0), self.check(4.0), self.check(6.0)],
                                      "wide": [self.wide(9.0, ("C.SL", 3, 1.0)), self.wide(4.0, ("C.SL", 5, 1.0))]}, rounds=3)
        self.assertFalse(ok)
        self.assertEqual((row["C.SL"], row["check"]), (3, 4.0))

    def test_no_check_result_stops_the_voice(self):
        self.assertEqual(self.settled(BASE, {"check": [None]})[0], False)


class RunTest(unittest.TestCase):
    def test_a_finished_step_is_not_run_again_with_the_same_values(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(f, "say", lambda k, t: None):
            f.ri.write(Path(d) / "V.json", {"1": BASE})
            bench = f.Bench(Path(d) / "V.json", d, "MODEL:X", "0")
            runs = []

            def process(args, **kw):
                runs.append(args)
                Path(args[args.index("--json") + 1]).write_text("{}", encoding="utf-8")
                return mock.Mock(stdout="", stderr="", returncode=0)
            with mock.patch.object(f.subprocess, "run", process):
                bench.run("check1_0", 1, "voicefit.py check", "--blocks", "2,4")
                bench.run("check1_0", 1, "voicefit.py check", "--blocks", "2,4")
                self.assertEqual(len(runs), 1)
                self.assertEqual((Path(runs[0][1]).name, runs[0][2]), ("voicefit.py", "check"))
                bench.update(1, {"M.TL": 1})
                bench.run("check1_0", 1, "voicefit.py check", "--blocks", "2,4")
                self.assertEqual(len(runs), 2)

    def test_voices_side_by_side_keep_each_others_changes(self):
        """同じ値のファイルに、12 音色が同時に書く。1 つでも消えれば、読んでから書くまでの間に割り込まれている"""
        with tempfile.TemporaryDirectory() as d, mock.patch.object(f, "say", lambda k, t: None):
            path = Path(d) / "V.json"
            f.ri.write(path, {str(k): BASE for k in range(1, 13)})

            def settle(bench, k, rounds, repeat):
                for v in range(1, 21):
                    bench.update(k, {"M.TL": v})
                return False
            with mock.patch.object(f, "settle", settle), mock.patch("sys.stdout", io.TextIOWrapper(io.BytesIO(), encoding="utf-8")):
                f.main([str(path), "--dir", d, "--patches", ",".join(map(str, range(1, 13))), "--port", "MODEL:X", "--device", "0", "--workers", "4"])
            self.assertEqual([r["M.TL"] for r in json.loads(path.read_text(encoding="utf-8")).values()], [20] * 12)

    def test_a_real_board_takes_one_voice_at_a_time(self):
        with mock.patch("sys.stdout", io.TextIOWrapper(io.BytesIO(), encoding="utf-8")), mock.patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            f.main(["V.json", "--dir", "x", "--patches", "1,2", "--port", "RE1:OPLL@1", "--device", "DUO", "--workers", "2"])


if __name__ == "__main__":
    unittest.main()
