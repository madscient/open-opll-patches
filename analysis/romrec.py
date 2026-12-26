"""内蔵の旋律の音色を決まった曲で鳴らす VGM を作る。推定の材料の録音に使う。

    py analysis/romrec.py make OUT.vgm

音色 1〜15 を順に、ch0・音量 0 で鳴らす。1 音色ごとに次の 4 音：
  F-Num 290 をブロック 2・4・6 で 1 秒ずつキーオンし、0.5 秒離す（識別性の計測と同じ形）
  F-Num 290・ブロック 4 を 5 秒キーオンし、1 秒離す（遅い減衰と解放を見る）
音の時刻は notes() が返す。ユーザー音色とリズムは使わない。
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
INSTRUMENTS = list(range(1, 16))
PATTERN = [(2, 1.0, 0.5), (4, 1.0, 0.5), (6, 1.0, 0.5), (4, 5.0, 1.0)]  # (ブロック, 保持, 解放) 秒


def notes():
    """(音色, ブロック, キーオンの秒, キーオフの秒) を鳴らす順に返す"""
    t = LEAD
    out = []
    for k in INSTRUMENTS:
        for block, hold, release in PATTERN:
            out.append((k, block, t, t + hold))
            t += hold + release
    return out


def make_song():
    events = [(0, 0x0E, 0x00), (0, 0x10, FNUM & 0xFF)]
    end = 0
    for k, block, on, off in notes():
        key = (block << 1) | (FNUM >> 8)
        events += [(round(on * R), 0x30, k << 4), (round(on * R), 0x20, 0x10 | key), (round(off * R), 0x20, key)]
        end = off
    events.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", CLOCK)
    for t, reg, val in events:
        w.wait(t - w.time)
        w.write(reg, val)
    w.wait(round((end + PATTERN[-1][2]) * R) - w.time)
    return w


def main(argv=None):
    ap = argparse.ArgumentParser(description="内蔵の旋律の音色を決まった曲で鳴らす VGM を作る")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make").add_argument("out")
    args = ap.parse_args(argv)
    make_song().save(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
