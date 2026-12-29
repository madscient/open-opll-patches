"""AR の読みが、読める範囲の端の値を決めたことにしないかの試験。"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for d in ("estimate", "analysis", "harness"):
    sys.path.insert(0, str(ROOT / d))
import arfit as a  # noqa: E402
import switchread as s  # noqa: E402


class SummaryTest(unittest.TestCase):
    def kind(self, *ok):
        return a.summarize(list(ok))["kind"]

    def test_the_last_value_below_the_limit_is_only_a_bound(self):
        """AR 9・KSR 1 だけが残っても、もっと速い音のことがある（VRC7 の 3 の正解は AR 11・KSR 1）"""
        self.assertEqual(self.kind((9, 1)), "least")
        self.assertEqual(self.kind((10, 0)), "least")

    def test_a_set_that_reaches_the_limit_is_only_a_bound(self):
        """YM2413B で AR 13・KSR 0 と AR 14・KSR 1 の音に残った候補"""
        self.assertEqual(self.kind((8, 0), (9, 0), (11, 0), (12, 0)), "least")
        self.assertEqual(self.kind((9, 1), (11, 0)), "least")

    def test_slower_values_are_decided(self):
        self.assertEqual(self.kind((9, 0)), "decided")
        self.assertEqual(self.kind((8, 1)), "decided")
        self.assertEqual(self.kind((5, 0), (6, 0)), "set")

    def test_faster_values_and_no_value(self):
        self.assertEqual(self.kind((11, 0), (15, 1)), "fast")
        self.assertEqual(self.kind(), "none")


class SwitchTest(unittest.TestCase):
    LIMIT = {0: 11, 1: 9}

    def test_the_end_of_the_range_is_not_an_answer(self):
        for both in ([(9, 1)], [(11, 0)], [(8, 0), (12, 0)]):
            self.assertEqual(s.readable_ar(both, self.LIMIT), [], both)

    def test_values_inside_the_range_are_kept(self):
        for both in ([(8, 1)], [(10, 0)], [(6, 1), (8, 0)], []):
            self.assertEqual(s.readable_ar(both, self.LIMIT), both)


if __name__ == "__main__":
    unittest.main()
