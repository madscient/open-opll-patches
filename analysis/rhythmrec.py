"""内蔵のリズムの音色を決まった曲で鳴らす VGM を作る。推定の材料の録音に使う。

    py analysis/rhythmrec.py make OUT.vgm [--repeat N --hold H --release R]

リズムモード（0Eh の b5）で、BD・SD・TOM・CYM・HH を 1 つずつ鳴らす。ch6・7・8 を同じ F-Num 290 にし、ブロックを BLOCKS の順に
替える。1 音ごとに HOLD 秒キーオンし（0Eh の各ビット）、RELEASE 秒離す。音量（36h〜38h）は VOLUME。
BD は ch6 の 2 つの演算子、HH と SD は ch7、TOM と CYM は ch8 を使い、HH と CYM の位相は ch7 と ch8 の両方から作られる
（模型を読んだ範囲）。音の時刻は notes() が返す。
--repeat は、楽器とブロックごとに同じ音を N 回続けて鳴らす（雑音の音は音ごとに形が違うので、何回も録って中央値で比べる）。
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))
import vgm  # noqa: E402

CLOCK = 3579545
R = vgm.VGM_RATE
LEAD = 0.5
FNUM = 290
BLOCKS = [2, 4, 6]
HOLD, RELEASE = 2.0, 1.0
VOLUME = 4  # 音量 0 では録音が振り切れた（台の音量は旋律に合わせてある）
# 0Eh のビット: BD 4、SD 3、TOM 2、CYM 1、HH 0
INSTRUMENTS = [("BD", 0x10), ("SD", 0x08), ("TOM", 0x04), ("CYM", 0x02), ("HH", 0x01)]


def notes(repeat=1, hold=HOLD, release=RELEASE):
    """(名前, ブロック, キーオンの秒, キーオフの秒) を鳴らす順に返す"""
    t = LEAD
    out = []
    for block in BLOCKS:
        for name, _ in INSTRUMENTS:
            for _ in range(repeat):
                out.append((name, block, t, t + hold))
                t += hold + release
    return out


def make_song(repeat=1, hold=HOLD, release=RELEASE):
    events = [(0, 0x0E, 0x20), (0, 0x36, VOLUME), (0, 0x37, VOLUME * 0x11), (0, 0x38, VOLUME * 0x11)]
    bits = dict(INSTRUMENTS)
    end = 0
    current = None
    for name, block, on, off in notes(repeat, hold, release):
        if block != current:
            # ブロックは、前の音の解放が終わった後（キーオンの 0.1 秒前）に替える
            at = round((on - 0.1) * R)
            for ch in (6, 7, 8):
                events += [(at, 0x10 + ch, FNUM & 0xFF), (at, 0x20 + ch, (block << 1) | (FNUM >> 8))]
            current = block
        events += [(round(on * R), 0x0E, 0x20 | bits[name]), (round(off * R), 0x0E, 0x20)]
        end = off + release
    events.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", CLOCK)
    for t, reg, val in events:
        w.wait(t - w.time)
        w.write(reg, val)
    w.wait(round(end * R) - w.time)
    return w


def main(argv=None):
    ap = argparse.ArgumentParser(description="内蔵のリズムの音色を決まった曲で鳴らす VGM を作る")
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("out")
    mk.add_argument("--repeat", type=int, default=1)
    mk.add_argument("--hold", type=float, default=HOLD)
    mk.add_argument("--release", type=float, default=RELEASE)
    args = ap.parse_args(argv)
    make_song(args.repeat, args.hold, args.release).save(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
