"""race.py の欄ごとの判定（効く区間だけを見る、頭の区間の差は全部の回に出たときだけ数える）を、作った数で確かめる"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "estimate"))
import race  # noqa: E402
import voicefit as vf  # noqa: E402

NAN = float("nan")


def segments_for(hold):
    vf.set_hold(hold)
    segs = list(vf.SEGMENTS)
    vf.set_hold(0.45)            # 既定の押す長さに戻す（ほかの試験が SEGMENTS を共有する）
    return segs


class SegmentsTest(unittest.TestCase):
    def test_short_hold(self):
        segs = segments_for(0.15)
        self.assertEqual(len(segs), 6)
        kinds = race.segment_kinds(segs, 0.15)
        self.assertEqual([("head" in k) for k in kinds], [True, True, True, False, False, False])
        self.assertEqual([("release" in k) for k in kinds], [False, False, False, False, True, True])
        self.assertEqual(race.field_segments("M.AR", segs, 0.15), [0, 1, 2])
        self.assertEqual(race.field_segments("C.RR", segs, 0.15), [3, 4, 5])
        self.assertEqual(race.field_segments("M.TL", segs, 0.15), [0, 1, 2, 3, 4, 5])

    def test_long_hold(self):
        segs = segments_for(3.0)
        self.assertEqual(len(segs), 8)
        self.assertEqual(race.field_segments("C.AR", segs, 3.0), [0, 1, 2])
        self.assertEqual(race.field_segments("M.DR", segs, 3.0), [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(race.field_segments("C.SL", segs, 3.0), [2, 3, 4, 5, 6])
        self.assertEqual(race.field_segments("C.RR", segs, 3.0), [3, 4, 5, 6, 7])

    def test_rr_and_eg_follow_the_envelope_type(self):
        segs = segments_for(3.0)
        # キャリアの EGT 1 は持続の段で止まるので、RR は離した後だけ。モジュレータは離すと止まる
        self.assertEqual(race.field_segments("C.RR", segs, 3.0, [{"C.EG": 1, "C.RR": 5}, {"C.EG": 1, "C.RR": 4}]), [7])
        self.assertEqual(race.field_segments("C.RR", segs, 3.0, [{"C.EG": 0, "C.RR": 5}, {"C.EG": 0, "C.RR": 4}]), [3, 4, 5, 6, 7])
        self.assertEqual(race.field_segments("M.RR", segs, 3.0, [{"M.EG": 0, "M.RR": 2}, {"M.EG": 0, "M.RR": 7}]), [3, 4, 5, 6])
        self.assertEqual(race.field_segments("M.RR", segs, 3.0, [{"M.EG": 1, "M.RR": 2}, {"M.EG": 1, "M.RR": 7}]), [])
        self.assertEqual(race.field_segments("M.EG", segs, 3.0), [3, 4, 5, 6])


class TakesTest(unittest.TestCase):
    def test_head_difference_must_repeat(self):
        head = [True, True, False]
        # 候補 0 は頭の差が 1 回目だけ、候補 1 は 2 回とも
        e = [[[6.0, 6.0, 0.0], [5.0, 5.0, 0.0]],
             [[0.0, 0.0, 0.0], [4.0, 4.0, 0.0]]]
        out = race.combine_takes(e, head)
        self.assertEqual(out[0].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(out[1].tolist(), [4.0, 4.0, 0.0])

    def test_one_take_leaves_head_out(self):
        out = race.combine_takes([[[6.0, 0.5]]], [True, False])
        self.assertTrue(np.isnan(out[0][0]))
        self.assertEqual(out[0][1], 0.5)


class VerdictTest(unittest.TestCase):
    def test_sl_decided_on_sustain_and_head_jitter_ignored(self):
        segs = segments_for(3.0)
        head = ["head" in k for k in race.segment_kinds(segs, 3.0)]
        cands = [{"C.SL": 7}, {"C.SL": 1}]
        # 1 回目だけ SL 7 の頭が外れ（揺れ）、SL 1 は持続の区間（5・6）で 2 回とも外れる。離した後（7）は比べられない
        t1 = [[6.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, NAN], [0.0, 0.0, 0.0, 0.0, 0.0, 4.5, 6.0, NAN]]
        t2 = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, NAN], [0.0, 0.0, 0.0, 0.0, 0.0, 4.3, 6.2, NAN]]
        per = {2: race.combine_takes([t1, t2], head)}
        r = race.verdicts(cands, per, segs, 3.0, 1.5)
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["state"], "decided")
        self.assertEqual(r[0]["kept"], [7])
        self.assertEqual(r[0]["rejected"], [1])

    def test_difference_in_one_segment_is_not_diluted(self):
        segs = segments_for(3.0)
        head = ["head" in k for k in race.segment_kinds(segs, 3.0)]
        # 実チップの YM2423 の 3 のキャリアの形: SL 1 の差は 0.44〜1.72 秒（区間 5）だけに出て、1.72 秒より後と離した後は比べられない。
        # SL の効く区間（2〜6）の平均では +1.1 で限界の内に入ってしまう
        cands = [{"C.SL": 7}, {"C.SL": 1}]
        t = [[0.0, 0.0, 0.0, 0.0, 0.0, -0.2, NAN, NAN], [0.0, 0.0, 0.0, 0.0, 0.0, 4.5, NAN, NAN]]
        r = race.verdicts(cands, {2: race.combine_takes([t, t], head)}, segs, 3.0, 1.5)
        self.assertEqual(r[0]["kept"], [7])
        self.assertEqual(r[0]["rejected"], [1])

    def test_modulator_rr_with_egt1_has_no_segment(self):
        segs = segments_for(3.0)
        head = ["head" in k for k in race.segment_kinds(segs, 3.0)]
        cands = [{"M.EG": 1, "M.RR": 2}, {"M.EG": 1, "M.RR": 7}]
        t = [[0.0] * 8, [0.0, 0.0, 0.0, 9.0, 9.0, 9.0, 9.0, 9.0]]
        r = race.verdicts(cands, {2: race.combine_takes([t, t], head)}, segs, 3.0, 1.5)
        self.assertEqual(r[0]["state"], "not comparable")

    def test_rr_not_comparable_without_release(self):
        segs = segments_for(0.15)
        head = ["head" in k for k in race.segment_kinds(segs, 0.15)]
        cands = [{"C.RR": 9}, {"C.RR": 7}]
        # RR が効く 3〜5 の区間に限界が無い。頭の差は 1 回目だけ
        t1 = [[0.0, 0.0, 0.0, NAN, NAN, NAN], [6.0, 6.0, 0.0, NAN, NAN, NAN]]
        t2 = [[0.0, 0.0, 0.0, NAN, NAN, NAN], [0.0, 0.0, 0.0, NAN, NAN, NAN]]
        r = race.verdicts(cands, {4: race.combine_takes([t1, t2], head)}, segs, 0.15, 1.5)
        self.assertEqual(r[0]["state"], "not comparable")

    def test_ar_kept_when_any_candidate_fits(self):
        segs = segments_for(0.15)
        head = ["head" in k for k in race.segment_kinds(segs, 0.15)]
        # (AR, SL) の 4 つ。AR 14 は SL 2 の組で合う（SL 4 の組は別の欄で外れているだけ）。AR は見分けられない
        cands = [{"M.AR": 15, "M.SL": 2}, {"M.AR": 14, "M.SL": 4}, {"M.AR": 14, "M.SL": 2}, {"M.AR": 15, "M.SL": 4}]
        t = [[0.0] * 6, [5.0, 5.0, 5.0, 5.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.0, 0.0, 0.0], [5.0, 5.0, 5.0, 5.0, 0.0, 0.0]]
        r = {x["field"]: x for x in race.verdicts(cands, {2: race.combine_takes([t, t], head)}, segs, 0.15, 1.5)}
        self.assertEqual(r["M.AR"]["state"], "not distinguished")
        self.assertEqual(r["M.SL"]["state"], "decided")
        self.assertEqual(r["M.SL"]["kept"], [2])


if __name__ == "__main__":
    unittest.main()
