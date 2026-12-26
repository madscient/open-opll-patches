"""ハーネス（harness/）の試験。

    py -m unittest discover -s tests -v

描画の試験は、エンジンの DLL を環境変数 NUKED_ENGINE_DLL・DSAEMU_ENGINE_DLL で受け取る。無ければ、
このリポジトリの隣にある NukedEngine・DSAemuEngine の Release の組み上がりを使う。DLL が見つからない
エンジンの試験は、理由を付けて飛ばす。
"""
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

ENGINES = {
    "Nuked": ("NUKED_ENGINE_DLL", ROOT.parent / "NukedEngine/build/bin/Release/NukedEngineApi.dll"),
    "DSAemu": ("DSAEMU_ENGINE_DLL", ROOT.parent / "DSAemuEngine/build/bin/Release/DSAemuEngine.dll"),
}

CLOCK = 3579545
KEYON = 11025   # 0.25 秒（VGM の標本）
KEYOFF = 35280  # 0.8 秒
END = 44100


def engine_path(name):
    env, default = ENGINES[name]
    path = Path(os.environ.get(env, default))
    return path if path.is_file() else None


def setUpModule():
    import provenance
    for name in ENGINES:
        path = engine_path(name)
        if path is not None:
            print(f"\n{name}: {provenance.describe(path)}", file=sys.stderr)


def opll_song():
    """ユーザー音色をほぼ正弦波にして、ch0 で F-Num 290・ブロック 4 を鳴らす"""
    w = vgm.Writer("YM2413", CLOCK)
    for reg, val in [(0x00, 0x21), (0x01, 0x21), (0x02, 0x3F), (0x03, 0x00),
                     (0x04, 0xF0), (0x05, 0xF0), (0x06, 0x00), (0x07, 0x0F)]:
        w.write(reg, val)
    w.write(0x30, 0x00)
    w.write(0x10, 0x22)
    w.wait(KEYON)
    w.write(0x20, 0x19)
    w.wait(KEYOFF - KEYON)
    w.write(0x20, 0x09)
    w.wait(END - KEYOFF)
    return w, 290 * (CLOCK / 72) / 2 ** (19 - 4)


def opl2_song():
    """ch0 の 2 演算子を FM でつなぎ、モジュレータを TL 63 にして F-Num 580・ブロック 4 を鳴らす"""
    w = vgm.Writer("YM3812", CLOCK)
    for reg, val in [(0x20, 0x21), (0x23, 0x21), (0x40, 0x3F), (0x43, 0x00),
                     (0x60, 0xF0), (0x63, 0xF0), (0x80, 0x00), (0x83, 0x0F), (0xC0, 0x00)]:
        w.write(reg, val)
    w.write(0xA0, 0x44)
    w.wait(KEYON)
    w.write(0xB0, 0x32)
    w.wait(KEYOFF - KEYON)
    w.write(0xB0, 0x12)
    w.wait(END - KEYOFF)
    return w, 580 * (CLOCK / 72) / 2 ** (20 - 4)


def peak_frequency(x, rate):
    windowed = x * np.hanning(len(x))
    n = len(x) * 8
    spec = np.abs(np.fft.rfft(windowed, n))
    k = int(np.argmax(spec[1:])) + 1
    a, b, c = np.log(spec[k - 1:k + 2])
    k += 0.5 * (a - c) / (a - 2 * b + c)
    return k * rate / n


class TestVgmRead(unittest.TestCase):
    def test_hand_built_file(self):
        header = bytearray(0x40)
        header[0:4] = b"Vgm "
        struct.pack_into("<I", header, 0x08, 0x150)
        struct.pack_into("<I", header, 0x10, CLOCK)
        struct.pack_into("<I", header, 0x34, 0x0C)
        body = bytes([
            0x51, 0x30, 0x00,
            0x61, 0x10, 0x00,      # 16
            0x51, 0x10, 0x22,
            0x62,                  # 735
            0x63,                  # 882
            0x7F,                  # 16
            0x50, 0x9F,            # SN76489：捨てる
            0xA1, 0x00, 0x00,      # 2 個目の YM2413：捨てる
            0x51, 0x20, 0x19,
            0x66,
        ])
        data = bytes(header) + body
        struct.pack_into("<I", header, 0x04, len(data) - 4)
        song = vgm.read(bytes(header) + body)
        self.assertEqual(song.chip, "YM2413")
        self.assertEqual(song.clock, CLOCK)
        self.assertEqual(song.events, [(0, 0x30, 0x00), (16, 0x10, 0x22), (1649, 0x20, 0x19)])
        self.assertEqual(song.total_samples, 1649)

    def test_writer_round_trip(self):
        w = vgm.Writer("YM2413", CLOCK)
        w.write(0x0E, 0x20)
        w.wait(70000)
        w.write(0x36, 0x12)
        w.wait(3)
        song = vgm.read(w.to_bytes())
        self.assertEqual(song.events, [(0, 0x0E, 0x20), (70000, 0x36, 0x12)])
        self.assertEqual(song.total_samples, 70003)
        self.assertEqual(song.clock, CLOCK)

    def test_writer_ym3812(self):
        w = vgm.Writer("YM3812", CLOCK)
        w.write(0xBD, 0x20)
        song = vgm.read(w.to_bytes())
        self.assertEqual(song.chip, "YM3812")
        self.assertEqual(song.events, [(0, 0xBD, 0x20)])

    def test_rejects_unknown_length(self):
        w = vgm.Writer("YM2413", CLOCK)
        data = bytearray(w.to_bytes())
        data[-1:] = bytes([0x68, 0x66, 0x66])
        with self.assertRaises(vgm.VgmError):
            vgm.read(bytes(data))

    def test_rejects_missing_end(self):
        data = vgm.Writer("YM2413", CLOCK).to_bytes()[:-1]
        with self.assertRaises(vgm.VgmError):
            vgm.read(data)


class RenderCase:
    engine = None

    def setUp(self):
        self.path = engine_path(self.engine)
        if self.path is None:
            self.skipTest(f"{self.engine} engine DLL not found (set {ENGINES[self.engine][0]})")

    def check(self, chip, song_fn, rate):
        writer, expected_hz = song_fn()
        song = vgm.read(writer.to_bytes())
        out_rate, left, right = vgm2wav.render(song, self.path, chip, rate)
        self.assertEqual(out_rate, rate)
        x = np.asarray(left, dtype=np.float64)
        self.assertEqual(len(x), END * rate // vgm.VGM_RATE)
        self.assertEqual(list(left), list(right))

        keyon = KEYON * rate // vgm.VGM_RATE
        keyoff = KEYOFF * rate // vgm.VGM_RATE
        dc = float(np.median(x[:keyon]))
        ac = np.abs(x - dc)
        peak = float(ac[keyon + rate // 20:keyoff].max())
        self.assertGreater(peak, 0.01)
        self.assertLess(float(ac[:keyon].max()), 0.01 * peak)
        onset = keyon + int(np.argmax(ac[keyon:] > 0.1 * peak))
        self.assertLessEqual(onset - keyon, rate * 5 // 1000, f"onset {onset}, key-on {keyon}")

        start = keyon + rate // 10
        hz = peak_frequency(x[start:start + rate * 4 // 10], rate)
        self.assertAlmostEqual(hz / expected_hz, 1.0, delta=0.005, msg=f"{hz:.2f} Hz vs {expected_hz:.2f} Hz")

    def test_opll_44100(self):
        self.check("OPLL", opll_song, 44100)

    def test_opll_48000(self):
        self.check("OPLL", opll_song, 48000)

    def test_opl2_44100(self):
        self.check("OPL2", opl2_song, 44100)

    def test_wav_file(self):
        writer, _ = opll_song()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.vgm"
            dst = Path(tmp) / "out.wav"
            writer.save(src)
            vgm2wav.main([str(src), str(dst), "--engine", str(self.path), "--chip", "OPLL", "--tail", "0.5"])
            raw = dst.read_bytes()
        self.assertEqual(raw[0:4], b"RIFF")
        self.assertEqual(raw[8:12], b"WAVE")
        tag, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", raw, 20)
        self.assertEqual((tag, channels, rate, byte_rate, align, bits), (3, 2, 44100, 44100 * 8, 8, 32))
        data_pos = raw.index(b"data")
        size = struct.unpack_from("<I", raw, data_pos + 4)[0]
        self.assertEqual(size, (END + 22050) * 8)
        self.assertEqual(len(raw), data_pos + 8 + size)


class TestRenderNuked(RenderCase, unittest.TestCase):
    engine = "Nuked"


class TestRenderDSAemu(RenderCase, unittest.TestCase):
    engine = "DSAemu"


if __name__ == "__main__":
    unittest.main()
