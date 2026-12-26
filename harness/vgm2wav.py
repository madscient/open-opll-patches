"""VGM を FmEngineApi のエンジンで描いて WAV に書く。

    py harness/vgm2wav.py IN.vgm OUT.wav --engine ENGINE.dll --chip OPLL [--rate 44100]
        [--clock HZ] [--tail SEC] [--part NAME=GAIN ...]

--chip はエンジンのチップの名前（OPLL・OPLLP・OPLLX・VRC7・OPL2 など）。OPLL 系は VGM の YM2413 の
書き込みを、OPL2 は YM3812 の書き込みを描く。クロックは VGM のヘッダーから取り、--clock で置き換えられる。
--part は部位ごとのゲイン（OPLL 系の MELODY・RHYTHM）。WAV は 32 ビットの浮動小数点の 2 チャンネル。
"""
import argparse
import struct
import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import provenance  # noqa: E402
import vgm  # noqa: E402
from fmengine import FmEngine  # noqa: E402

ENGINE_TO_VGM = {
    "OPLL": "YM2413",
    "OPLL-B": "YM2413",
    "OPLLP": "YM2413",
    "OPLLP-B": "YM2413",
    "OPLL2": "YM2413",
    "OPLLX": "YM2413",
    "VRC7": "YM2413",
    "OPL2": "YM3812",
}

_CHUNK = 1 << 16


def render(song, engine_path, chip, rate=vgm.VGM_RATE, clock=None, tail=0.0, parts=None):
    """song（vgm.Vgm）を描いて (標本化周波数, L, R) を返す。L・R は array('f')"""
    if ENGINE_TO_VGM.get(chip) != song.chip:
        raise ValueError(f"engine chip {chip} does not take {song.chip} writes")
    left = array("f")
    right = array("f")
    with FmEngine(engine_path, rate) as eng:
        if chip not in eng.supported_chips():
            raise ValueError(f"{eng.path.name} does not support {chip}: {eng.supported_chips()}")
        out_rate = eng.sample_rate
        chip_id = eng.add_chip(chip, clock or song.clock)
        for part, gain in (parts or {}).items():
            eng.set_part_gain(chip_id, part, gain, gain)

        done = 0

        def run_until(target):
            nonlocal done
            while done < target:
                n = min(target - done, _CHUNK)
                l, r = eng.generate(n)
                left.extend(l)
                right.extend(r)
                done += n

        for time, reg, value in song.events:
            run_until(time * out_rate // vgm.VGM_RATE)
            eng.write(chip_id, reg, value)
        run_until(song.total_samples * out_rate // vgm.VGM_RATE + round(tail * out_rate))
    return out_rate, left, right


def write_wav(path, rate, left, right):
    """32 ビットの浮動小数点（WAVE_FORMAT_IEEE_FLOAT）、2 チャンネルで書く"""
    frames = len(left)
    data = array("f", bytes(8 * frames))
    data[0::2] = left
    data[1::2] = right
    if sys.byteorder != "little":
        data.byteswap()
    payload = data.tobytes()
    fmt = struct.pack("<HHIIHHH", 3, 2, rate, rate * 8, 8, 32, 0)
    fact = struct.pack("<I", frames)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(fact)) + (8 + len(payload))
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", riff_size) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
        f.write(b"fact" + struct.pack("<I", len(fact)) + fact)
        f.write(b"data" + struct.pack("<I", len(payload)) + payload)


def _part_arg(text):
    name, _, gain = text.partition("=")
    if not name or not gain:
        raise argparse.ArgumentTypeError("--part takes NAME=GAIN")
    return name, float(gain)


def main(argv=None):
    ap = argparse.ArgumentParser(description="VGM を FmEngineApi のエンジンで描いて WAV に書く")
    ap.add_argument("vgm")
    ap.add_argument("wav")
    ap.add_argument("--engine", required=True, help="FmEngineApi の DLL")
    ap.add_argument("--chip", required=True, help="エンジンのチップの名前")
    ap.add_argument("--rate", type=int, default=vgm.VGM_RATE)
    ap.add_argument("--clock", type=int, default=None)
    ap.add_argument("--tail", type=float, default=0.0, help="VGM の終わりの後に描く秒数")
    ap.add_argument("--part", type=_part_arg, action="append", default=[])
    args = ap.parse_args(argv)

    if args.chip not in ENGINE_TO_VGM:
        ap.error(f"unsupported chip: {args.chip}")
    song = vgm.load(args.vgm, ENGINE_TO_VGM[args.chip])
    print(f"vgm2wav: {provenance.describe(args.engine)}", file=sys.stderr)
    rate, left, right = render(song, args.engine, args.chip, args.rate, args.clock, args.tail,
                               dict(args.part))
    write_wav(args.wav, rate, left, right)
    return 0


if __name__ == "__main__":
    sys.exit(main())
