"""pairdiff の「差が残る」の判定の試験。"""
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
for d in ("estimate", "analysis", "harness"):
    sys.path.insert(0, str(ROOT / d))
import pairdiff as p  # noqa: E402


def judged(length, places):
    """高さ 2 つ × 区間 2 つの (差, 雑音)（dB）から、差が残るとされた所の数"""
    now = np.array(places, dtype=float).reshape(2, 2, 2)
    patch = SimpleNamespace(now=now, blocks=[0, 1], length=length, data={b: (None,) * 5 + (10,) for b in (0, 1)})
    return p.summary("x", 1, patch)[1]


class JudgeTest(unittest.TestCase):
    QUIET = (-30.0, -30.0)

    def test_short_and_long_notes_have_their_own_limit(self):
        # 雑音 -30dB の上に +9dB: 短い音では偶然の範囲、長い音では差
        rows = [self.QUIET, (-21.0, -30.0), self.QUIET, self.QUIET]
        self.assertEqual(judged("S", rows), 0)
        self.assertEqual(judged("L", rows), 1)

    def test_the_long_note_limit_is_between_seven_and_eight(self):
        rows = [self.QUIET, (-22.3, -30.0), self.QUIET, self.QUIET]
        self.assertEqual(judged("L", rows), 1)
        rows = [self.QUIET, (-22.7, -30.0), self.QUIET, self.QUIET]
        self.assertEqual(judged("L", rows), 0)

    def test_clear_difference_is_found_in_both(self):
        rows = [self.QUIET, (-19.0, -30.0), self.QUIET, (-18.0, -30.0)]
        self.assertEqual(judged("S", rows), 2)
        self.assertEqual(judged("L", rows), 2)

    def test_very_low_noise_does_not_make_a_faint_difference_count(self):
        # 雑音 -60dB の上に +30dB でも、差は -30dB で、下限の -35dB からは +5dB
        rows = [self.QUIET, (-30.0, -60.0), self.QUIET, self.QUIET]
        self.assertEqual(judged("S", rows), 0)
        self.assertEqual(judged("L", rows), 0)


class OrderTest(unittest.TestCase):
    def test_each_side_goes_first_in_half_of_the_pairs(self):
        values = {str(k): [[0] * 8, []] for k in (1, 2, 3)}
        with mock.patch.object(p.ri, "smallest", lambda v, inert=(): (dict(p.MARK), [])):
            for pairs, length in ((4, "L"), (10, "S")):
                _, plan = p.song(values, [1, 2, 3], [1, 3, 5, 7], pairs, length)
                first = {}
                for k, b, rom, i, t in plan:
                    if k:
                        first.setdefault((k, b), {}).setdefault(i, []).append((t, rom))
                self.assertEqual(len(first), 12)
                for key, v in first.items():
                    self.assertEqual(sum(min(q)[1] for q in v.values()), pairs // 2, key)


class SwitchTest(unittest.TestCase):
    """内蔵音色 13 で鳴らし始め、60ms 後に 3 番か、その値のユーザー音色へ替える曲"""
    VALUES = {"3": dict(p.MARK, **{"C.DR": 7, "C.SL": 0, "C.RR": 0})}

    def song(self, **more):
        with mock.patch.object(p.mf, "write_events", lambda events, end: events):
            events, plan = p.song(self.VALUES, [3], [4], 4, "S", **more)
        return events, [q for q in plan if q[0]]

    def last(self, events, reg, at):
        """その時刻までにレジスタに書いた最後の値"""
        return [v for t, r, v in events if r == reg and t <= at][-1]

    def test_both_sides_change_by_one_write_at_the_same_delay(self):
        events, plan = self.song(first=(13, 0.06))
        self.assertEqual(len(plan), 8)
        for k, b, rom, i, t in plan:
            at = round(t * p.mf.R)
            on = at - round(0.06 * p.mf.R)
            self.assertEqual(self.last(events, 0x30, at - 100), 0xD0)
            self.assertTrue(any(r == 0x20 and v & 0x10 and abs(q - on) <= 1 for q, r, v in events))
            during = [(r, v) for q, r, v in events if on + 1 < q <= at + 1]
            self.assertEqual(during, [(0x30, 0x30 if rom else 0x00)])

    def test_the_voice_is_written_as_it_stands_in_the_table(self):
        for more in ({"first": (13, 0.06)}, {}):
            events, plan = self.song(**more)
            self.assertEqual({self.last(events, 5, round(q[4] * p.mf.R)) for q in plan}, {0xF7})

    def test_pairs_stay_on_the_same_phase_of_the_envelope_clock(self):
        _, plan = self.song(first=(13, 0.06))
        for i in range(4):
            a, b = sorted(q[4] for q in plan if q[3] == i)
            step = (b - a) * p.mf.RATE / p.vf.EG_TICK
            self.assertAlmostEqual(step, round(step), delta=0.01)
            self.assertGreater(b - a, 0.06 + p.TAKES["S"][1] + 0.1)


class StepsTest(unittest.TestCase):
    def test_the_level_after_a_fast_decay_can_be_traded(self):
        """TL + 4 × SL の等しい値へ、一度に動ける（YM2413B の 11 の SL 0・TL 7 から SL 1・TL 3 へ）"""
        v = dict({n: 0 for n in p.op.FIELDS}, **{"M.TL": 7, "M.SL": 0})
        self.assertTrue(any(3 in g.get("M.TL", ()) and 1 in g.get("M.SL", ()) for g in p.steps(v)))
        for tl in (0, 63):
            for g in p.steps(dict(v, **{"M.TL": tl})):
                self.assertTrue(all(0 <= q <= 63 for q in g.get("M.TL", ())))


class LengthsTest(unittest.TestCase):
    """長さの違う録音を一度に渡したとき"""

    def run_main(self, cmd, lengths):
        """lengths は録音ごとの長さ。(出た行, 判定に渡った (長さ, 音の並び))"""
        seen, out = [], io.TextIOWrapper(io.BytesIO(), encoding="utf-8")

        def patch(v, k, takes, length, *a):
            seen.append((length, takes[k, 0]))
            return SimpleNamespace(now=None, blocks=[0], length=length)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(p, "load", lambda rec, length, plan: {(1, 0): [Path(rec).stem]}), \
                mock.patch.object(p, "Patch", patch), mock.patch.object(p, "summary", lambda name, k, q: (f"{k} {q.length}", 0)), contextlib.redirect_stdout(out):
            (Path(d) / "V.json").write_text("{}", encoding="utf-8")
            recs = [str(Path(d) / f"r{i}.wav") for i in range(len(lengths))]
            for rec, length in zip(recs, lengths):
                Path(rec).with_suffix(".notes.json").write_text(json.dumps({"length": length, "plan": [], "voices": {"1": {}}}), encoding="utf-8")
            p.main([cmd, "--values", str(Path(d) / "V.json"), "--patch", "1", "--rec", *recs])
        out.flush()
        return out.buffer.getvalue().decode("utf-8").splitlines(), seen

    def test_now_reads_each_length_by_itself(self):
        lines, seen = self.run_main("now", ["S", "L", "S"])
        self.assertEqual(seen, [("S", ["r0", "r2"]), ("L", ["r1"])])
        self.assertEqual(lines, ["S: 1 S", "L: 1 L"])

    def test_one_length_is_printed_as_before(self):
        self.assertEqual(self.run_main("now", ["L", "L"]), (["1 L"], [("L", ["r0", "r1"])]))

    def test_solve_refuses_mixed_lengths(self):
        with self.assertRaises(SystemExit):
            self.run_main("solve", ["S", "L"])


class KeepHiddenTest(unittest.TestCase):
    """鳴らし通した音で選んだ値を書き戻すとき、その音では効かない欄を、今の値から消さない"""
    NOW = dict(p.MARK, **{"M.DR": 9, "M.SL": 0, "M.EG": 0, "M.RR": 3, "C.DR": 5, "C.SL": 4, "C.EG": 0, "C.RR": 6})

    def test_a_side_that_sounds_the_same_keeps_its_hidden_fields(self):
        best = dict(self.NOW, **{"M.DR": 0, "M.TL": 9, "C.RR": 7})
        self.assertEqual(p.keep_hidden(best, self.NOW), dict(self.NOW, **{"M.TL": 9, "C.RR": 7}))

    def test_a_side_that_sounds_different_is_taken_as_found(self):
        best = dict(self.NOW, **{"M.DR": 0, "M.RR": 4})
        self.assertEqual(p.keep_hidden(best, self.NOW), best)


if __name__ == "__main__":
    unittest.main()
