"""録音の経路のコンデンサ（低域の落ち方）と大きさの比を、答えの分かるユーザー音色で測る。modelhead.COUPLING と GAIN の出所。

    py estimate/coupling.py --port P --device N --out REC.wav --model-out MODEL.wav [--model-port MODEL:OPLL]

同じ曲を実チップと模型で鳴らし、模型の波形に 1 次の高域通過を 2 段掛けて、録音との差が最も小さい角の周波数を探す。大きさは全部の音で 1 つ、時刻のずれは音ごとに
合わせる。模型に鳴らすのはユーザー音色だけ。経路（台・録音機・チップのスロット）が変わったら測り直す。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for d in (HERE, ROOT / "analysis", ROOT / "harness"):
    sys.path.insert(0, str(d))
import hwcheck  # noqa: E402
import modfit as mf  # noqa: E402
import modelhead as mh  # noqa: E402
import opllpatch as op  # noqa: E402
import voicefit as vf  # noqa: E402

BASE = dict({n: 0 for n in op.FIELDS}, **{"C.ML": 1, "C.DR": 8, "C.SL": 6, "C.RR": 13, "M.ML": 1, "M.AR": 11, "M.DR": 15, "M.SL": 8, "M.RR": 13})
# 低いブロックの頭の速い変調は、低い成分を広く含む
VOICES = [dict(BASE, **{"C.AR": 13, "M.KSL": 1, "M.FB": 6, "M.TL": 21, "M.DM": 1}), dict(BASE, **{"C.AR": 13, "M.TL": 21}),
          dict(BASE, **{"C.AR": 14, "M.KSL": 1, "M.FB": 7, "M.TL": 23})]
BLOCKS, CHANNELS, REPEAT, HOLD = (2, 4), (0, 6), 4, 0.06
BEFORE, AFTER, SLACK = 0.004, 0.045, 0.003     # 比べる範囲（キーオンの前・後）と、ずれの幅（秒）
CORNERS = (0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 100, 150)


def song():
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x37, 0xFF), (0, 0x38, 0xFF)]
    plan = []
    kill = op.encode(vf.KILL)
    for _ in range(REPEAT):
        for voice in VOICES:
            for b in BLOCKS:
                for ch in CHANNELS:
                    key = (b << 1) | (mf.FNUM >> 8)
                    on = round((mf.HW_LEAD + 0.12 + len(plan) * vf.EG_TICK / mf.RATE) * mf.R)
                    at = lambda s: on + round(s * mf.R)     # noqa: E731,B023
                    ev += [(at(-0.11), i, q) for i, q in enumerate(kill)]
                    ev += [(at(-0.11), 0x30 + ch, 0x0F), (at(-0.11), 0x10 + ch, mf.FNUM & 0xFF), (at(-0.11), 0x20 + ch, key)]
                    ev += [(at(-0.10), 0x20 + ch, 0x10 | key), (at(-0.07), 0x20 + ch, key)]
                    ev += [(at(-0.05), i, q) for i, q in enumerate(op.encode(voice))] + [(at(-0.05), 0x30 + ch, 0x00)]
                    ev += [(on, 0x20 + ch, 0x10 | key), (at(HOLD), 0x20 + ch, key)]
                    plan.append(on / mf.R)
    end = plan[-1] + HOLD + 0.2
    return mf.write_events(ev, end), np.array(plan)


def load(path):
    rate, x = hwcheck.read_wav(str(path))
    x = np.asarray(x, dtype=float)
    x = np.concatenate([x - np.median(x), np.zeros(2 * rate)])
    return x if rate == mh.RATE else mh.resample(x, rate)


def shift_of(x, plan):
    total = np.concatenate([[0.0], np.cumsum(x ** 2)])

    def g(q):
        return total[np.minimum(((plan + q) * mh.RATE).astype(int), len(total) - 1)]
    # 音の間隔（0.33 秒）の取り違えは、最初の音の前の無音で避ける
    return max(np.arange(0, 1.2, 0.001), key=lambda q: (g(q + 0.02) - 2 * g(q) + g(q - 0.02)).sum())


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="録音の経路のコンデンサの角の周波数と大きさの比を測る")
    ap.add_argument("--port", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-out", required=True)
    ap.add_argument("--model-port", default="MODEL:OPLL")
    ap.add_argument("--save", help="最も合った角の周波数と大きさの比を、この JSON に書く（道具は modelhead.BOARD を読む）")
    args = ap.parse_args(argv)
    sg, plan = song()
    mf.record_if_needed(sg, Path(args.out), args.port, args.device)
    mf.record_if_needed(sg, Path(args.model_out), args.model_port, "0")
    chip, model = load(args.out), load(args.model_out)
    sc, sm = shift_of(chip, plan), shift_of(model, plan)
    n = 1 << int(np.ceil(np.log2(len(model) + mh.RATE)))
    M = np.fft.rfft(model, n)
    f = np.fft.rfftfreq(n, 1 / mh.RATE)
    w0, w1, slack = int(BEFORE * mh.RATE), int(AFTER * mh.RATE), int(SLACK * mh.RATE)
    real = [chip[int((t + sc) * mh.RATE) - w0:int((t + sc) * mh.RATE) + w1] for t in plan]

    def residual(corners):
        H = np.ones(len(f), dtype=complex)
        for c in corners:
            if c:
                H *= 1j * f / (1j * f + c)
        y = np.fft.irfft(M * H, n)
        pairs = []
        for a, t in zip(real, plan):
            i = int((t + sm) * mh.RATE)
            b = y[i - w0 - slack:i + w1 + slack]
            m = 1 << int(np.ceil(np.log2(len(b) + 8)))
            B = np.fft.rfft(b, m)
            Z = np.zeros(2 * m + 1, dtype=complex)
            Z[:m // 2 + 1] = B * np.conj(np.fft.rfft(a, m))
            k = int(np.argmax(np.fft.irfft(Z, 4 * m)[:(2 * slack + 1) * 4])) / 4
            pairs.append((a, np.fft.irfft(B * np.exp(2j * np.pi * np.fft.rfftfreq(m) * k), m)[:len(a)]))
        g = sum((a * b).sum() for a, b in pairs) / sum((b * b).sum() for _, b in pairs)
        e = [((a - g * b) ** 2).sum() / (a ** 2).sum() for a, b in pairs]
        return 10 * np.log10(np.mean(e)), g, e
    rows = {}

    def tried(c):
        c = tuple(sorted(c))
        if c not in rows:
            rows[c] = residual(c)
        return rows[c][0]
    best = min(((c, c) for c in CORNERS), key=tried)
    # 片方ずつ動かして、動かなくなるまで
    while True:
        near = [(a, b) for a in CORNERS for b in CORNERS if a <= b and abs(CORNERS.index(a) - CORNERS.index(best[0])) <= 2 and abs(CORNERS.index(b) - CORNERS.index(best[1])) <= 2]
        new = min(near, key=tried)
        if new == best:
            break
        best = new
    print(f"no coupling {tried((0, 0)):.1f} dB, gain {rows[(0, 0)][1]:.3f}")
    for c in sorted(rows, key=lambda c: rows[c][0])[:5]:
        print(f"  corners {c} Hz: {rows[c][0]:.1f} dB, gain {rows[c][1]:.3f}")
    e = np.array(rows[best][2]).reshape(REPEAT, len(VOICES), len(BLOCKS), len(CHANNELS))
    for v in range(len(VOICES)):
        print(f"  voice {v}: " + "  ".join(f"block {b} ch{ch} {10 * np.log10(np.median(e[:, v, i, j])):.1f} dB" for i, b in enumerate(BLOCKS) for j, ch in enumerate(CHANNELS)))
    if args.save:
        Path(args.save).write_text(json.dumps({"coupling": list(best), "gain": round(rows[best][1], 4)}) + "\n", encoding="utf-8")
        print(f"wrote {args.save}: corners {best} Hz, gain {rows[best][1]:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
