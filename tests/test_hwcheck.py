"""analysis/hwcheck.py と harness/vgm2hw.py の試験。実チップは使わない。

hwcheck の解析は、エンジンの描画を録音の代わりにして確かめる。DSAemuEngine は書き込みで音が乱れず、
NukedEngine は書き込みのたびに 8 標本が 0 になるので、乱れを見つけられるかの対照になる。
DLL は test_harness.py と同じ探し方。
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "tests"))
import hwcheck  # noqa: E402
import vgm  # noqa: E402
import vgm2hw  # noqa: E402
import vgm2wav  # noqa: E402
from test_harness import engine_path  # noqa: E402

MODULES = {"modules": [
    {"name": "RE1-YM2413", "clock": 3579545,
     "chips": [{"chip": "OPLL", "alternatives": ["OPLLX", "OPLL2", "OPLLP"], "ports": [{"address": 0, "data": 1}]}]},
    {"name": "RE1-TWO", "clock": 8000000, "chips": [{"chip": "A"}, {"chip": "B"}]},
]}


class TestProfile(unittest.TestCase):
    def test_default_chip(self):
        profile, chip, clock = vgm2hw.build_profile(MODULES, "RE1-YM2413", None, 0, "COM3")
        self.assertEqual(profile, {"interfaces": [{"type": "SPFM_LIGHT", "port": "COM3",
                                                   "slots": [{"slot": 0, "module": "RE1-YM2413"}]}]})
        self.assertEqual((chip, clock), ("OPLL", 3579545))

    def test_alternative_chip(self):
        profile, chip, _ = vgm2hw.build_profile(MODULES, "RE1-YM2413", "OPLLP", 1, "COM4")
        self.assertEqual(profile["interfaces"][0]["slots"], [{"slot": 1, "module": "RE1-YM2413", "chip": "OPLLP"}])
        self.assertEqual(chip, "OPLLP")

    def test_rejects(self):
        for module, chip in (("RE1-YM2413", "OPL2"), ("RE1-NONE", None), ("RE1-TWO", None)):
            with self.assertRaises(ValueError):
                vgm2hw.build_profile(MODULES, module, chip, 0, "COM3")

    def test_re1_module_is_found_by_chip(self):
        modules = {"modules": MODULES["modules"] + [
            {"name": "RE1-YM3812_3526", "clock": 3579545, "chips": [{"chip": "OPL2", "alternatives": ["OPL"]}]}]}
        for chip, module, entry_chip in (("OPLL", "RE1-YM2413", None), ("OPLLP", "RE1-YM2413", "OPLLP"), ("OPL2", "RE1-YM3812_3526", None)):
            with self.subTest(chip=chip):
                profile, name, open_params = vgm2hw.build_re1_profile(modules, chip, 3, "MOTHER")
                iface = profile["interfaces"][0]
                self.assertEqual((name, iface["type"], iface["description"]), (module, "RE1", "MOTHER"))
                self.assertEqual(iface["slots"][0]["module"], module)
                self.assertEqual(iface["slots"][0].get("chip"), entry_chip)
                self.assertEqual((iface["slots"][0]["slot"], open_params), (3, {"type": "RE1", "slot": 3}))
        for chip, slot in (("OPNA", 0), ("OPLL", 16)):
            with self.subTest(chip=chip, slot=slot), self.assertRaises(ValueError):
                vgm2hw.build_re1_profile(modules, chip, slot, "MOTHER")


def render_check(engine, rate):
    path = engine_path(engine)
    if path is None:
        raise unittest.SkipTest(f"{engine} engine DLL not found")
    song = vgm.read(hwcheck.make_song().to_bytes())
    out_rate, left, right = vgm2wav.render(song, path, "OPLL", rate)
    tmp = tempfile.TemporaryDirectory()
    wav = Path(tmp.name) / "check.wav"
    vgm2wav.write_wav(wav, out_rate, left, right)
    return tmp, hwcheck.measure(wav)


class TestHwcheck(unittest.TestCase):
    def test_clean_engine(self):
        tmp, r = render_check("DSAemu", 44100)
        with tmp:
            self.assertEqual(r["onsets"], hwcheck.COUNT_A + 1)
            self.assertLess(np.abs(r["interval_dev_ms"]).max(), 0.1)
            self.assertLess(np.abs(r["onset_dev_ms"]).max(), 0.1)
            self.assertAlmostEqual(r["hz"] / hwcheck.EXPECTED_HZ, 1.0, delta=1e-4)
            for ev in r["events"]:
                self.assertLess(abs(ev["phase_jump_deg"]), 1.0, ev["name"])
                self.assertLess(abs(ev["level_db"]), 0.05, ev["name"])
                if ev["glitch_ratio"] is not None:
                    self.assertLess(ev["glitch_ratio"], 2.0, ev["name"])

    def test_detects_write_dropouts(self):
        tmp, r = render_check("Nuked", 49715)
        with tmp:
            self.assertEqual(r["onsets"], hwcheck.COUNT_A + 1)
            ratios = [ev["glitch_ratio"] for ev in r["events"] if ev["glitch_ratio"] is not None]
            self.assertEqual(len(ratios), 2)
            for ratio in ratios:
                self.assertGreater(ratio, 4.0)


if __name__ == "__main__":
    unittest.main()
