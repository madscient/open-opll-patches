"""estimate/voicefiles.py の試験。値は試験用の並びで、どの音色のものでもない。"""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "estimate"))
import voicefiles as vf  # noqa: E402

FILES = ("ym2413b", "ymf281", "ym2423", "vrc7")
DRUMS = {"BD": "B0 B1 B2 B3 B4 B5 B6 B7", "HH/SD": "4B A0 C2 C3 C4 C5 C6 C7", "TOM/CYM": "D0 D1 D2 D3 D4 D5 D6 D7"}


def voice(chip, number):
    """チップと番号が読み取れる 8 バイト"""
    return bytes([FILES.index(chip) + 1, number, 0, 0, 0, 0, 0, 0xEE])


class VoiceFilesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data, self.out = Path(self.tmp.name) / "data", Path(self.tmp.name) / "out"
        self.data.mkdir()
        for chip in FILES:
            self.table(chip, range(15, 0, -1))
        sets = [{"name": n, "registers": r} for n, r in reversed(DRUMS.items())]
        (self.data / "rhythm.json").write_text(json.dumps({"sets": sets}), encoding="utf-8")

    def table(self, chip, numbers, undetermined=()):
        patches = [{"number": k, "registers": voice(chip, k).hex(" ").upper(), "undetermined": list(undetermined)} for k in numbers]
        (self.data / f"{chip}.json").write_text(json.dumps({"patches": patches}), encoding="utf-8")

    def test_bluemsx_file_has_four_banks_in_the_order_the_emulator_reads(self):
        voices, _ = vf.write(self.data, self.out)
        body = voices.read_bytes()
        self.assertEqual((voices.name, len(body)), ("y8960_opll_voices.bin", 576))
        for i, chip in enumerate(("ym2413b", "ym2423", "ymf281", "vrc7")):
            bank = body[144 * i:144 * (i + 1)]
            for k in range(1, 16):
                self.assertEqual(bank[8 * (k - 1):8 * k], voice(chip, k))
            # SD の 01h（A0h）だけが、HH の 00h（4Bh）の VIB と MULT を受け取って EBh になる
            self.assertEqual(bank[120:].hex(" ").upper(), "B0 B1 B2 B3 B4 B5 B6 B7 4B EB C2 C3 C4 C5 C6 C7 D0 D1 D2 D3 D4 D5 D6 D7")

    def test_mame_files_hold_the_table_as_it_is(self):
        _, archive = vf.write(self.data, self.out)
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(sorted(z.namelist()), ["README.txt", "ds1001/ds1001_instruments.bin", "ym2413/ym2413_instruments.bin",
                                                    "ym2423/ym2423_instruments.bin", "ymf281/ymf281_instruments.bin"])
            self.assertIn("not ROM dumps", z.read("README.txt").decode("utf-8"))
            for chip, device in (("ym2413b", "ym2413"), ("ym2423", "ym2423"), ("ymf281", "ymf281"), ("vrc7", "ds1001")):
                body = z.read(f"{device}/{device}_instruments.bin")
                self.assertEqual(body, b"".join(voice(chip, k) for k in range(1, 16)) + bytes.fromhex("".join(DRUMS.values())))

    def test_the_same_table_gives_the_same_bytes(self):
        first = [p.read_bytes() for p in vf.write(self.data, self.out)]
        self.assertEqual(first, [p.read_bytes() for p in vf.write(self.data, self.out / "again")])

    def test_an_incomplete_table_is_refused(self):
        self.table("ymf281", range(1, 15))
        with self.assertRaises(SystemExit):
            vf.write(self.data, self.out)
        self.table("ymf281", range(1, 16), ["M.AR"])
        with self.assertRaises(SystemExit):
            vf.write(self.data, self.out)


if __name__ == "__main__":
    unittest.main()
