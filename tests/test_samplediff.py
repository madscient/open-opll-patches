"""samplediff の数え方と、候補の渡し方の試験。"""
import contextlib
import io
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
import samplediff as f  # noqa: E402

RATE = 1000
# pairdiff.song の並び: (音色, ブロック, 内蔵音色か, 対の番号, キーオンの秒)。音色 0 は目印の音
PLAN = [(0, 7, False, 0, 0.2), (1, 4, False, 0, 0.5), (1, 4, True, 0, 1.0), (1, 4, False, 1, 1.5)]


class CountTest(unittest.TestCase):
    def test_only_the_notes_of_the_voice_are_counted(self):
        y = np.sin(np.arange(2000) / 5) * 1000
        x = y.copy()
        self.assertEqual(f.count(x, y, RATE, PLAN), {"notes": 2, "different": 0, "worst_db": None, "first_ms": None, "same": True})
        x[1700:1800] += 100
        r = f.count(x, y, RATE, PLAN)
        self.assertEqual((r["notes"], r["different"], r["worst_db"], r["first_ms"], r["same"]), (2, 1, -20.0, 200.0, False))

    def test_a_difference_outside_the_notes_is_not_the_same(self):
        y = np.ones(2000)
        x = y.copy()
        x[100] += 1
        r = f.count(x, y, RATE, PLAN)
        self.assertEqual((r["different"], r["same"]), (0, False))


class TryTest(unittest.TestCase):
    def run_main(self, *more):
        """比べた (値, 音色) と、出した JSON"""
        seen = []

        def compare(values, k, case, folder):
            v = json.loads(Path(values).read_text(encoding="utf-8"))[str(k)]
            seen.append((k, v["C.SL"], v["C.RR"]))
            good = v["C.SL"] == 2 and v["C.RR"] == 7
            return {"notes": 2, "different": 0 if good else 1, "worst_db": None if good else -3.0, "first_ms": None if good else 0.0, "same": good}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(f, "compare", compare), mock.patch.object(sys, "stdout", mock.Mock()):
            path = Path(d) / "V.json"
            path.write_text(json.dumps({k: {"C.SL": 1, "C.RR": 0} for k in ("1", "4")}), encoding="utf-8")
            f.main([str(path), "--dir", d, "--json", str(Path(d) / "out.json"), *more])
            return seen, json.loads((Path(d) / "out.json").read_text(encoding="utf-8"))

    def test_the_file_is_compared_as_it_is(self):
        seen, out = self.run_main("--patches", "1,4")
        self.assertEqual((set(seen), list(out)), ({(1, 1, 0), (4, 1, 0)}, ["1", "4"]))

    def test_each_candidate_changes_only_its_fields(self):
        seen, out = self.run_main("--patches", "1", "--try", "now;C.SL=2;C.SL=2,C.RR=7")
        self.assertEqual(list(dict.fromkeys(seen)), [(1, 1, 0), (1, 2, 0), (1, 2, 7)])
        self.assertEqual([k for k, r in out.items() if all(e["same"] for e in r.values())], ["1 C.SL=2,C.RR=7"])

    def test_a_field_that_does_not_exist_stops(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main("--patches", "1", "--try", "C.XX=2")


if __name__ == "__main__":
    unittest.main()
