"""録音の読みを値のファイルにまとめる規則の試験。読みは手で書く。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for d in ("estimate", "analysis", "harness"):
    sys.path.insert(0, str(ROOT / d))
import assemble as a  # noqa: E402

NOTHING = {w: None for w in ("rom", "fast", "edge", "sl", "deep", "hold", "attack")}


def sl(k, v):
    return {"key": k, "sl": v}


class AssembleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = []

    def takes(self, *docs):
        """docs は回ごとの {ファイル名: 中身}"""
        folders = []
        for i, doc in enumerate(docs):
            d = Path(self.tmp.name) / f"{len(list(Path(self.tmp.name).iterdir()))}_{i}"
            d.mkdir()
            for name, rows in doc.items():
                (d / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
            folders.append(d)
        return a.load(folders)

    def made(self, *docs, model=False):
        return a.make(self.takes(*docs), 1 if model else 2, model, self.log.append)

    def hidden(self, **ops):
        return {"ops": {o: dict(NOTHING, **e) for o, e in ops.items()}}

    def test_a_value_needs_two_takes_that_agree(self):
        self.assertEqual(self.made({"sl": [sl(1, 4), sl(2, 4), sl(3, 4)]}, {"sl": [sl(1, 4), sl(2, 5), sl(3, None)]})["1"]["C.SL"], 4)
        v = self.made({"sl": [sl(1, 4), sl(2, 4), sl(3, 4)]}, {"sl": [sl(1, 4), sl(2, 5), sl(3, None)]})
        self.assertEqual((v["2"]["C.SL"], v["3"]["C.SL"]), (None, None))
        self.assertEqual(self.made({"sl": [sl(2, 4)]}, model=True)["2"]["C.SL"], 4)

    def test_a_third_take_can_hold_only_what_was_missing(self):
        v = self.made({"sl": [sl(1, 4), sl(3, 4)]}, {"sl": [sl(1, 4), sl(3, None)]}, {"sl": [sl(3, 4)]})
        self.assertEqual((v["1"]["C.SL"], v["3"]["C.SL"]), (4, 4))
        # 3 回目も全部の回と合わなければ使わない
        self.assertIsNone(self.made({"sl": [sl(3, 4)]}, {"sl": [sl(3, 4)]}, {"sl": [sl(3, 5)]})["3"]["C.SL"])

    def test_one_file_can_hold_two_takes(self):
        row = lambda *t: {"patch": 1, "takes": [{"best": b, "tie": tie} for b, tie in t]}
        self.assertEqual(self.made({"ksl": [row((2, False), (2, False))]}, {"sl": []})["1"]["C.KSL"], 2)
        self.assertIsNone(self.made({"ksl": [row((2, False), (2, True))]}, {"sl": []})["1"]["C.KSL"])
        self.assertIsNone(self.made({"ksl": [row((2, False), (3, False))]}, {"sl": []})["1"]["C.KSL"])

    def test_a_file_that_does_not_decide_does_not_spoil_the_one_that_does(self):
        """組の決まらなかった rom の窓は外れていることがあり、重ねると共通の値が無くなる"""
        window = lambda *best: {"fit": True, "top": [[list(b), 0.1] for b in best] + [[[9, 9, 7, 1, 1, 0], 90.0]]}
        d = Path(self.tmp.name)
        for name, windows in {"b0": [window((1, 2, 0, 0, 0, 5))], "rom": [window((1, 2, 3, 0, 0, 5), (1, 4, 3, 0, 0, 9))], "rom2": [window((1, 2, 0, 0, 0, 5), (1, 2, 1, 0, 0, 5))]}.items():
            (d / f"{name}.json").write_text(json.dumps([{"patch": 1, "windows": windows}]), encoding="utf-8")
        files = lambda *names: [str(d / f"{n}.json") for n in names]
        self.assertEqual(a.mf.decided_sets(files("b0", "rom"), 1), ((1, 2), [0], [0], [0]))
        self.assertIsNone(a.mf.decided_sets(files("rom"), 1)[0])
        # どちらも組が決まっていれば、両方を重ねて狭める
        self.assertEqual(a.mf.decided_sets(files("rom2"), 1)[1], [0, 1])
        self.assertEqual(a.mf.decided_sets(files("b0", "rom2"), 1)[1], [0])

    def test_contradicting_readings_are_both_left_out(self):
        dr = {"name": "patch 1", "dr": [[5, 0]], "sl": 3, "sustain": None}
        v = self.made({"sl": [sl(1, 4)], "dr": [dr]}, model=True)
        # drfreeze の C.SL が外れているなら、同じ道具の C.DR も疑わしい
        self.assertEqual((v["1"]["C.SL"], v["1"]["C.DR"]), (None, None))
        self.assertTrue(any("contradict" in q for q in self.log))

    def test_the_switched_readings_win(self):
        v = self.made({"sl": [sl(1, 4)], "hidden": self.hidden(**{"1C": {"rom": [[5, 0, 3, 2]]}})}, model=True)
        self.assertEqual([v["1"][f"C.{n}"] for n in ("DR", "KR", "SL", "EG", "RR")], [5, 0, 3, 0, 2])
        self.assertTrue(any("does not fit" in q for q in self.log))

    def test_joint_candidates_are_narrowed_together(self):
        """KSR が AR の読みで決まれば、KSR と組で残っていた DR も決まる"""
        e = {"rom": [[5, 0, 3, 2], [4, 1, 3, 2]], "attack": [[12, 1], [13, 1]]}
        v = self.made({"hidden": self.hidden(**{"1M": e})}, model=True)["1"]
        self.assertEqual((v["M.DR"], v["M.KR"], v["M.AR"]), (4, 1, [12, 13]))

    def test_forms_that_sound_the_same(self):
        ops = self.hidden(**{"1M": {"hold": [[0, 0], [0, 1]]}, "1C": {"hold": [[0, 0], [0, 1]]}, "2M": {"hold": [[0, 0], [3, 1]]}})
        # 離した後の速さ 7 は、EGT 0 か、EGT 1・RR 7
        rr = [{"name": "patch 1", "result": {"kind": "decided", "pairs": [[7, 0]]}}]
        chip = self.made({"hidden": ops, "rr": rr}, {"hidden": ops, "rr": rr})
        self.assertEqual([chip["1"][n] for n in ("M.EG", "M.RR", "C.EG", "C.RR")], [0, 0, 0, 0])
        model = self.made({"hidden": ops, "rr": rr}, model=True)["1"]
        self.assertEqual((model["M.EG"], model["M.RR"]), (0, 0))
        self.assertIsNone(model["C.EG"])
        # 速さ 3 が残っていれば、EGT 0・RR 0 と決めない
        self.assertIsNone(chip["2"]["M.RR"])

    def test_the_switched_forms_need_controls(self):
        lfo = lambda *ks, ok=(1, 0, 0, 1): [{"key": k, "ok": [list(ok)]} for k in ks]
        # 1・2 は対照と同じ、3 は対照が無い
        v = self.made({"lfo": lfo(1, 2), "lfosw": lfo(1, 2, 3)}, model=True)
        self.assertEqual(v["3"]["C.AM"], 1)
        # 対照と 1 つ同じ、1 つ違う: 使わない。対照の値も残す
        v = self.made({"lfo": lfo(1, 2), "lfosw": lfo(1, 3) + lfo(2, ok=(0, 0, 0, 1))}, model=True)
        self.assertEqual((v["2"]["C.AM"], v["3"]["C.AM"]), (1, None))

    def test_check_names_the_value_outside_the_readings(self):
        takes = self.takes({"hidden": self.hidden(**{"1M": {"rom": [[5, 0, 3, 2]]}})})
        row = {n: 0 for n in a.op.FIELDS}
        good = {str(k): dict(row) for k in a.PATCHES}
        good["1"].update({"M.DR": 5, "M.SL": 3, "M.RR": 2})
        self.assertEqual(a.misfits(good, takes, 1), [])
        bad = json.loads(json.dumps(good))
        bad["1"]["M.DR"], bad["2"]["C.AR"] = 6, None
        self.assertEqual([q.split(":")[0] for q in a.misfits(bad, takes, 1)], ["1", "2"])
        # 空いた欄のある音色でも、決まった欄は照らす
        bad["1"]["C.AM"] = None
        self.assertEqual([q.split(" ")[1] for q in a.misfits(bad, takes, 1) if q.startswith("1:")], ["not", "M.DR/M.KR/M.SL/M.EG/M.RR"])

    def test_an_existing_file_is_kept(self):
        d = Path(self.tmp.name)
        (d / "sl.json").write_text(json.dumps([sl(1, 4)]), encoding="utf-8")
        (d / "V.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(SystemExit):
            a.main(["make", str(d / "V.json"), "--takes", str(d), "--model"])
        self.assertEqual((d / "V.json").read_text(encoding="utf-8"), "{}")


if __name__ == "__main__":
    unittest.main()
