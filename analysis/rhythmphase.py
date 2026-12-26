"""リズムの HH・CYM の AM・VIB を、LFO の位相を選んで測る。

    py analysis/rhythmphase.py record --port P --device N --out REC.wav
    py analysis/rhythmphase.py read REC.wav

TEST の b1 を立てている間は LFO が頭で止まる。戻す時刻をキーオンの何 ms 前にするかで、音の頭に来る LFO の位相を選べる。
AM は、減りの無い所と最も深い所（4.8dB）で、HH と CYM の平均の大きさを比べる。VIB は、高い側の山と低い側の山で、線の高さを比べる：
- HH の VIB は SD で見る。SD の位相は HH の位相のビットから作られ、HH の 2 倍の高さの線が立つ
- CYM の VIB は、ch7 の F ナンバーを 0 にした CYM で見る。HH の側のビットが止まり、CYM の 16 倍の線だけが残る。HH の止まった位相によっては線が立たず、
  高さが読めない音がある（そういう音は散らばり、読めた音は 1 か所に集まる）
対照は、AM と VIB を立てた旋律のユーザー音色（ch0）。これが動かなければ、LFO の位相を選べていない。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for d in (HERE, ROOT / "estimate", ROOT / "harness"):
    sys.path.insert(0, str(d))
import hwcheck  # noqa: E402
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import voicefit as vf  # noqa: E402

PERIOD, KEY, HOLD = 0.30, 0.17, 0.06          # 1 音の枠の長さ、キーオン、押す長さ（秒）
AM_PERIOD, VIB_PERIOD = 210 * 64 / mf.RATE, 8 * 1024 / mf.RATE
AM_AT = (0.005, AM_PERIOD / 2 - 0.012)        # 減りの無い所・最も深い所が、音の頭の 25ms に来る
VIB_AT = (2 * VIB_PERIOD / 8 + 0.0005, 6 * VIB_PERIOD / 8 + 0.0005)     # 8 段のうち、高い側の山・低い側の山の段がキーオンで始まる
F = mf.FNUM * mf.RATE
# 名前: (鳴らすビット。None は対照, ch7 の F ナンバー, ch7 のブロック, ch8 のブロック, 位相, 位相ごとの音の数, 線の高さ Hz。None は大きさを見る)
CASES = {"HH AM": (0x01, mf.FNUM, 4, 4, AM_AT, 24, None), "CYM AM": (0x02, mf.FNUM, 5, 5, AM_AT, 32, None),
         "HH VIB": (0x08, mf.FNUM, 6, 4, VIB_AT, 12, 2 * F / 2 ** 13), "CYM VIB": (0x02, 0, 0, 3, VIB_AT, 12, 16 * F / 2 ** 16),
         "control AM": (None, mf.FNUM, 0, 0, AM_AT, 4, None), "control VIB": (None, mf.FNUM, 0, 0, VIB_AT, 4, F / 2 ** 14)}
CONTROL = dict({n: 0 for n in op.FIELDS}, **{"M.TL": 63, "M.AR": 15, "M.DR": 15, "M.SL": 15, "M.RR": 15, "C.ML": 1, "C.AR": 15, "C.EG": 1, "C.RR": 15, "C.AM": 1, "C.PM": 1})


def song():
    lo, hi = mf.FNUM & 0xFF, mf.FNUM >> 8
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00)]
    notes = [(name, i) for name, c in CASES.items() for i in (0, 1) for _ in range(c[5])]
    notes = [notes[i] for i in np.random.default_rng(3).permutation(len(notes))]
    plan = []
    for n, (name, i) in enumerate(notes):
        bit, f7, b7, b8, when, _, _ = CASES[name]
        t = mf.HW_LEAD + n * PERIOD
        at = lambda s: round((t + s) * mf.R)     # noqa: E731,B023
        ev += [(at(0), 0x0F, 0x02), (at(0), 0x0E, 0x00)] + [(at(0), q, v) for q, v in enumerate(op.encode(vf.KILL))]
        ev += [(at(0), 0x30 + c, 0x0F) for c in (0, 7, 8)] + [(at(0), 0x10 + c, lo) for c in (0, 7, 8)]
        ev += [(at(0.003), 0x20 + c, 0x10 | (7 << 1) | hi) for c in (0, 7, 8)] + [(at(0.020), 0x20 + c, (7 << 1) | hi) for c in (0, 7, 8)]
        on = at(KEY)
        if bit is None:
            ev += [(at(0.028), q, v) for q, v in enumerate(op.encode(CONTROL))] + [(at(0.028), 0x30, 0x00), (at(0.028), 0x20, (5 << 1) | hi)]
            key = [(on, 0x20, 0x10 | (5 << 1) | hi), (on + round(HOLD * mf.R), 0x20, (5 << 1) | hi)]
        else:
            ev += [(at(0.028), 0x17, f7 & 0xFF), (at(0.028), 0x27, (b7 << 1) | (f7 >> 8)), (at(0.028), 0x28, (b8 << 1) | hi)]
            ev += [(at(0.028), 0x36, 0x0F), (at(0.028), 0x37, 0x00), (at(0.028), 0x38, 0x00), (at(0.028), 0x0E, 0x20)]
            key = [(on, 0x0E, 0x20 | bit), (on + round(HOLD * mf.R), 0x0E, 0x20)]
        ev += [(on - round(when[i] * mf.R), 0x0F, 0x00)] + key
        plan.append((name, i, on / mf.R))
    ev.sort(key=lambda e: e[0])
    end = plan[-1][2] + 0.2
    return mf.write_events(ev + [(round(end * mf.R), 0x0E, 0x00), (round(end * mf.R), 0x0F, 0x00)], end), plan


def cents(q, rate, f0):
    """q の 2〜19.5ms（VIB の 1 段の中）で、f0 の近くの最も強い線の高さ（f0 からのセント）"""
    a, b = int(0.002 * rate), int(0.0195 * rate)
    n = np.arange(a, b)
    seg = q[a:b] * np.hanning(b - a)
    c = np.linspace(-40, 40, 321)
    return float(c[int(np.argmax([abs((seg * np.exp(-2j * np.pi * f0 * 2 ** (v / 1200) * n / rate)).sum()) for v in c]))])


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="リズムの HH・CYM の AM・VIB を、LFO の位相を選んで測る")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--port", required=True)
    r.add_argument("--device", required=True)
    r.add_argument("--out", required=True)
    sub.add_parser("read").add_argument("wav", nargs="+")
    args = ap.parse_args(argv)
    sg, plan = song()
    if args.cmd == "record":
        mf.record_if_needed(sg, Path(args.out), args.port, args.device)
        print(f"{args.out}: {len(plan)} notes, {sg.time / mf.R:.0f} s")
        return 0
    for wav in args.wav:
        path = Path(wav).with_suffix(".late.json")
        bad = np.array([t for t, ms in json.loads(path.read_text(encoding="utf-8")) if ms > 5.0] or [-1.0]) if path.exists() else np.array([-1.0])
        keep = [p for p in plan if np.abs(bad - p[2]).min() > 1e-3]
        rate, x = hwcheck.read_wav(str(wav))
        x = np.asarray(x, dtype=float)
        x = np.concatenate([x - np.median(x), np.zeros(rate)])
        total = np.concatenate([[0.0], np.cumsum(x ** 2)])
        T = np.array([t for _, _, t in keep])

        def g(q):
            return total[((T + q) * rate).astype(int)]
        s = max(mf.shift_range(wav), key=lambda q: np.median(np.log(g(q + 0.003) - g(q) + 1e-12) - np.log(g(q) - g(q - 0.003) + 1e-12)))
        print(f"{wav}: shift {s:.4f} s")
        for name, c in CASES.items():
            seg = [[x[int((t + s) * rate):int((t + s + 0.05) * rate)] for n, i, t in keep if n == name and i == k] for k in (0, 1)]
            if c[6] is None:
                a, b = int(0.003 * rate), int(0.025 * rate)
                p = [np.array([np.mean(q[a:b] ** 2) for q in part]) for part in seg]
                db = [10 * np.log10(q.mean()) for q in p]
                err = np.hypot(*[4.34 * q.std() / q.mean() / np.sqrt(len(q)) for q in p])
                print(f"  {name:12s} difference {db[0] - db[1]:+6.2f} ± {err:.2f} dB (AM 1 moves about 4)")
            else:
                v = [np.array([cents(q, rate, c[6]) for q in part]) for part in seg]
                near = [f"{np.median(q):+6.1f} ({int((np.abs(q - np.median(q)) <= 1).sum())} of {len(q)} within 1)" for q in v]
                print(f"  {name:12s} median cents {near[0]} against {near[1]} (VIB 1 gives about +12 and -12)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
