"""estimate/regimage.py の試験。表に書く 8 バイトと、鳴らし通した音で区別できない値の規則。値は試験用で、どの音色のものでもない。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in ("estimate", "analysis"):
    sys.path.insert(0, str(ROOT / d))
import opllpatch as op  # noqa: E402
import regimage as ri  # noqa: E402

PLAIN = dict.fromkeys(op.FIELDS, 0)
# モジュレータは SL 0 と DR 9、キャリアは DR 0・EGT 0・RR 0 と SL 6
HIDDEN = dict(PLAIN, **{"M.ML": 13, "C.ML": 2, "M.AR": 15, "M.DR": 9, "M.SL": 0, "M.RR": 3, "C.AR": 14, "C.DR": 0, "C.SL": 6, "C.RR": 0})
WRITTEN, SOUNDED = "0C 02 00 00 F9 E0 03 60", "0C 02 00 00 F0 E0 03 00"


def text(values):
    return " ".join(f"{b:02X}" for b in op.encode(values))


class ImageTest(unittest.TestCase):
    def test_a_field_that_only_a_switched_note_can_hear_stays_in_the_table(self):
        self.assertEqual(text(ri.image(HIDDEN)[0]), WRITTEN)
        self.assertEqual(text(ri.smallest(HIDDEN)[0]), SOUNDED)

    def test_every_output_writes_the_same_eight_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            for stem, key in (("ym2413b", "4"), ("rhythm", "BD")):
                path = Path(d) / f"{stem}.json"
                path.write_text(json.dumps({key: dict(HIDDEN, check=0.5)}), encoding="utf-8")
                ri.export(Path(d) / "out", [path])
                doc = json.loads((Path(d) / "out" / f"{stem}.json").read_text(encoding="utf-8"))
                self.assertEqual((doc.get("patches") or doc.get("sets"))[0]["registers"], WRITTEN)
            cells = " | ".join(f"`{b}`" for b in WRITTEN.split())
            self.assertIn(cells, ri.readme_tables([Path(d) / "ym2413b.json"]))
            self.assertIn(cells, ri.rhythm_table(Path(d) / "rhythm.json"))

    def test_an_undetermined_field_is_named(self):
        v, loose = ri.image(dict(HIDDEN, **{"M.DR": [9, 10]}))
        self.assertEqual((v["M.DR"], loose), (9, ["M.DR"]))


if __name__ == "__main__":
    unittest.main()
