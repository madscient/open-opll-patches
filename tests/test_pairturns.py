"""対を交互に録る道具（pairturns.py）と、模型の標本ごとの比べ（samplediff.py）の試験。録音はしない。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for d in ("estimate", "analysis", "harness"):
    sys.path.insert(0, str(ROOT / d))
import pairturns as t  # noqa: E402
import samplediff as s  # noqa: E402

VOICE = {n: 0 for n in t.op.FIELDS}


class JobTest(unittest.TestCase):
    def test_a_job(self):
        self.assertEqual(t.parse_job("11:S:2:null;now;C.AR=12,C.SL=3"), (11, "S", 2, ["null", "now", "C.AR=12,C.SL=3"]))
        self.assertEqual(t.parse_job("6:13@0.06:4:null;now")[1], "13@0.06")

    def test_a_wrong_job_stops_before_recording(self):
        for job in ("11:S:2", "11:X:2:now", "11:S:2:C.ZZ=1", "11:S:2:C.AR=16", "11:S:2:later"):
            with self.assertRaises(SystemExit, msg=job):
                t.parse_job(job)


class TurnsTest(unittest.TestCase):
    def run_turns(self, job, points):
        """(録った順の [(値, 引数)], 候補ごとの点)"""
        made = []

        def record(argv):
            opts = argv[argv.index("--values") + 1]
            made.append((json.loads(Path(opts).read_text(encoding="utf-8"))["1"], argv))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(t.p, "main", record), mock.patch.object(t, "read", lambda *a: (points.pop(0), "")):
            return made, t.turns(t.parse_job(job), {"1": VOICE}, Path(d), "P", "D", 1, lambda q: None)

    def test_the_candidates_take_turns(self):
        """1 回目の全部の候補の後に 2 回目を録る"""
        made, points = self.run_turns("1:S:2:null;now;C.AR=12", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual([("--null" in a, v["C.AR"]) for v, a in made], [(True, 0), (False, 0), (False, 12)] * 2)
        self.assertEqual(points, {"null": [1.0, 4.0], "now": [2.0, 5.0], "C.AR=12": [3.0, 6.0]})
        # 回ごとに別の録音にする。同じ名前だと、録音の使い回しで 1 回しか録らない
        outs = [a[a.index("--out") + 1] for _, a in made]
        self.assertEqual(len(set(outs)), 6)

    def test_the_conditions(self):
        a = self.run_turns("1:9@0.01:1:now", [0.0])[0][0][1]
        self.assertEqual(a[a.index("--first") + 1], "9@0.01")
        a = self.run_turns("1:L:1:now", [0.0])[0][0][1]
        self.assertEqual(a[a.index("--length") + 1], "L")


class CountTest(unittest.TestCase):
    RATE = 1000
    # 目印 1 つと、(内蔵, ユーザー) の対 2 つ。1 音 1 秒
    PLAN = [(0, 7, False, 0, 0.5), (1, 4, True, 0, 1.5), (1, 4, False, 0, 2.5), (1, 4, False, 1, 3.5), (1, 4, True, 1, 4.5)]

    def test_equal_waves(self):
        y = np.sin(np.arange(5500))
        r = s.count(y, y.copy(), self.RATE, self.PLAN)
        self.assertEqual((r["notes"], r["different"], r["same"]), (2, 0, True))

    def test_a_difference_is_counted_in_its_note(self):
        y = np.ones(5500)
        x = y.copy()
        x[2600] = 1.1
        r = s.count(x, y, self.RATE, self.PLAN)
        self.assertEqual((r["notes"], r["different"], r["worst_db"], r["first_ms"], r["same"]), (2, 1, -20.0, 100.0, False))

    def test_a_difference_outside_the_notes_is_not_called_the_same(self):
        y = np.ones(5500)
        x = y.copy()
        x[100] = 2
        r = s.count(x, y, self.RATE, self.PLAN)
        self.assertEqual((r["different"], r["same"]), (0, False))


if __name__ == "__main__":
    unittest.main()
