"""analysis/opllpatch.py の試験。期待値はユーザー音色のレジスタの並び（00h〜07h）から手で計算した。"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import opllpatch as op  # noqa: E402


class TestOpllPatch(unittest.TestCase):
    def test_decode_by_hand(self):
        p = op.decode(bytes([0xE6, 0x31, 0xA8, 0xDA, 0x26, 0x60, 0x3F, 0xD4]))
        self.assertEqual(
            (p["M.AM"], p["M.PM"], p["M.EG"], p["M.KR"], p["M.ML"]), (1, 1, 1, 0, 6))
        self.assertEqual(
            (p["C.AM"], p["C.PM"], p["C.EG"], p["C.KR"], p["C.ML"]), (0, 0, 1, 1, 1))
        self.assertEqual((p["M.KSL"], p["M.TL"]), (2, 40))
        self.assertEqual((p["C.KSL"], p["C.DC"], p["M.DM"], p["M.FB"]), (3, 1, 1, 2))
        self.assertEqual((p["M.AR"], p["M.DR"], p["C.AR"], p["C.DR"]), (2, 6, 6, 0))
        self.assertEqual((p["M.SL"], p["M.RR"], p["C.SL"], p["C.RR"]), (3, 15, 13, 4))

    def test_round_trip(self):
        rng = random.Random(0)
        for _ in range(200):
            regs = bytearray(rng.randrange(256) for _ in range(8))
            regs[3] &= ~0x20
            self.assertEqual(op.encode(op.decode(bytes(regs))), bytes(regs))

    def test_fields_cover_all_used_bits(self):
        used = [0] * 8
        for reg, shift, bits in op.FIELDS.values():
            mask = ((1 << bits) - 1) << shift
            self.assertEqual(used[reg] & mask, 0)
            used[reg] |= mask
        self.assertEqual(used, [0xFF, 0xFF, 0xFF, 0xDF, 0xFF, 0xFF, 0xFF, 0xFF])
        self.assertEqual(sum(op.size(n) for n in op.FIELDS if n.startswith("M.")), 166)
        self.assertEqual(sum(op.size(n) for n in op.FIELDS if n.startswith("C.")), 94)


if __name__ == "__main__":
    unittest.main()
