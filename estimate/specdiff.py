"""途中で音色を替えた対（pairdiff.py record --first）を、倍音の並び（短い窓の振幅スペクトル）で比べる。

    py estimate/specdiff.py --patch K[,K...] --rec REC.wav --null-rec NULL.wav

対ごとに 2 音の振幅スペクトルの差を取り、対の平均の大きさ（差）と、対の平均の誤差（雑音）を、音のスペクトルに対する dB で出す。
--null-rec は、同じ条件で 2 音とも内蔵音色にした録音（record --null）。同じ数を並べて出すので、差がその揺れの内かを見る。
大きさの比（pairdiff.py env）は、FM では変調の深さが変わっても全体の電力が変わらないので、モジュレータの違いがほとんど見えない。ここではそれを見る。
位相を捨てるので、キーオンの時刻の小さな揺れに左右されない。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "analysis", HERE.parent / "harness"):
    sys.path.insert(0, str(d))
import modelhead as mh  # noqa: E402
import pairdiff as p  # noqa: E402
import pairenv as pe  # noqa: E402

# 長さごとの (窓の秒数, 窓の始まりの秒数)。始まりは替えた時から
WIN = {"S": (0.020, np.arange(0, 0.161, 0.010)), "L": (0.060, np.concatenate([np.arange(0, 0.3, 0.03), np.arange(0.3, 1.5, 0.1)]))}


def spectra(q, starts, size):
    w = np.hanning(size)
    f = np.fft.rfftfreq(size, 1 / mh.RATE)
    keep = (f >= 60) & (f <= 18000)
    return np.array([np.abs(np.fft.rfft(q[a:a + size] * w))[keep] for a in starts])


def compare(pairs, length):
    """pairs [(内蔵音色の波形, ユーザー音色の波形)] から (差, 雑音, 窓の始まり（ミリ秒）, 使った対の数)"""
    dur, at = WIN[length]
    size = int(dur * mh.RATE)
    starts = ((p.PRE + 0.001 + at) * mh.RATE).astype(int)
    A = np.array([spectra(a, starts, size) for a, _ in pairs])
    U = np.array([spectra(u, starts, size) for _, u in pairs])
    d = A - U
    far = (d ** 2).sum(axis=(1, 2))
    d = d[far <= 5 * np.median(far)]
    power = (U.mean(axis=0) ** 2).sum(axis=1)
    top = np.maximum(power, power.max() * 10 ** -2.5)
    diff = 10 * np.log10((d.mean(axis=0) ** 2).sum(axis=1) / top)
    noise = 10 * np.log10((d.var(axis=0, ddof=1) / len(d)).sum(axis=1) / top)
    return diff, noise, at * 1000, len(d)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="途中で音色を替えた対を、短い窓の振幅スペクトルで比べる")
    ap.add_argument("--patch", required=True)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--null-rec", required=True)
    args = ap.parse_args(argv)
    ks = [int(k) for k in args.patch.split(",")]
    got = {}
    for name, f in (("pair", args.rec), ("null", args.null_rec)):
        takes, _, length, _ = pe.takes_of([f], ks)
        got[name] = {key: compare(v, length) for key, v in takes.items()}
    for key in sorted(got["pair"]):
        cells = []
        for name in ("pair", "null"):
            diff, noise, at, n = got[name][key]
            over = diff - noise
            i = int(np.argmax(over))
            cells.append(f"{name} over the noise: mean {over.mean():+5.1f} max {over[i]:+5.1f} dB at {at[i]:4.0f}ms (diff {diff[i]:6.1f} dB, pairs {n})")
        print(f"{key[0]:2d} block {key[1]}: " + " | ".join(cells))


if __name__ == "__main__":
    main()
