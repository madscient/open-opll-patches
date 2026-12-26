"""リズムの 5 音を何十回も鳴らし、平均した大きさの移り方から、エンベロープの速さと段の深さを読む。

    py analysis/rhythmavg.py record --port P --device N --out REC.wav [--blocks 2,4,6] [--notes 40] [--hold 0.35] [--gap 0.15]
        [--parts BD,SD,TOM,CYM,HH] [--volume 0] [--test 0]
    py analysis/rhythmavg.py curve REC.wav [--json OUT]
    py analysis/rhythmavg.py fit REC.wav [REC2.wav ...] [--parts SD,TOM,CYM,HH] [--band SD=300-20000,...]

HH・SD・CYM は、雑音とほかの演算子の位相から作られ、音ごとに波形が違う。1 音ずつ比べると揺れに埋もれるが、同じ音の電力を何十音も平均すれば、
波形の違いは消えて、演算子のエンベロープだけが残る。curve は、楽器とブロックごとに、平均の電力から床の電力を引いた大きさ（dB、山を 0）を、頭からの時刻で出す。
fit は、平均の移り方に、DR の傾きで SL まで下がり、その後を RR の傾きで下がる（EGT 1 なら止まる）折れ線を当てる。傾きは、速さ r = 4R + rks（rks は KSR 0 で
ブロック ÷ 2、1 で 2 × ブロック + F ナンバーの最上位）から SLOPE × (4 + r の下 2 ビット) × 2^(r ÷ 4) dB/ms（OPLL のエンベロープは 0.375dB 刻みで、TOM・SD・HH の
DR の段の傾きの比がブロック 2・4・6 で 5:6:7 になり、この式と合った）。ブロックごとの大きさと、頭の遅れだけを合わせ、全部のブロックを 1 組の値で当てる。
チップの出す値は 8 ビットの大きさに切り捨てられ、小さい音ほど理屈より小さくなる（−35dB で約 1dB）。HH は小さい段（sin 0x34）と大きい段（sin 0xD0）から
できているので、もっと早く効く。折れ線にこの切り捨てを掛けてから比べる。切り捨てた値に足す端数（LSB）はチップで違い、--lsb auto で合う値を選ぶ。
曲の中身（楽器・ブロック・時刻）は、録音の隣の .notes.json に書く。1 つの楽器だけを鳴らし、ほかの楽器の音量は最小にする。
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

BITS = {"BD": 0x10, "SD": 0x08, "TOM": 0x04, "CYM": 0x02, "HH": 0x01}
CHANNEL = {"BD": 6, "SD": 7, "HH": 7, "TOM": 8, "CYM": 8}
# (レジスタ, 上の 4 ビットか)。37h は HH が上・SD が下、38h は TOM が上・CYM が下、36h は BD が下
VOLUME = {"BD": (0x36, False), "SD": (0x37, False), "HH": (0x37, True), "TOM": (0x38, True), "CYM": (0x38, False)}
FNUM = mf.FNUM
LEAD = 0.5
SLOPE = 0.375 / (72 / 3579.545) / 65536      # dB/ms
BAND = {"SD": (300, 20000), "TOM": (300, 20000), "CYM": (3000, 20000), "HH": (3000, 20000), "BD": (40, 20000)}
FIT_FROM_MS, FIT_TO_MS = 5.0, 340.0
NOISE_DB = 0.35                      # 折れ線で表せない細かいうねりとして見込む誤差
LSB = (-0.4, -0.2, 0.0, 0.2, 0.4)     # 切り捨てた値に足す端数の候補
# 波形の段の大きさ（それぞれ同じ割合で出る）。TOM・BD は正弦波なので、振幅の中の 8 点で代える
STEPS = {"HH": np.sin(2 * np.pi * np.array([0x34, 0xD0]) / 1024), "SD": np.array([1.0]), "CYM": np.array([1.0]),
         "TOM": np.sin(np.pi / 2 * (np.arange(8) + 0.5) / 8), "BD": np.sin(np.pi / 2 * (np.arange(8) + 0.5) / 8)}
EDGES_MS = np.concatenate([np.arange(0, 10, 0.5), np.arange(10, 40, 2), np.arange(40, 400, 10)])


def make_song(parts, blocks, notes, hold, gap, volume, test):
    ev = [(0.0, 0x0F, test), (0.0, 0x0E, 0x20)]
    plan = []
    t = LEAD
    for b in blocks:
        for ch in (6, 7, 8):
            ev += [(t, 0x10 + ch, FNUM & 0xFF), (t, 0x20 + ch, (b << 1) | (FNUM >> 8))]
        for p in parts:
            regs = {0x36: 0x0F, 0x37: 0xFF, 0x38: 0xFF}
            r, high = VOLUME[p]
            regs[r] = (regs[r] & 0x0F) | (volume << 4) if high else (regs[r] & 0xF0) | volume
            ev += [(t, r, v) for r, v in regs.items()]
            t += 0.05
            for _ in range(notes):
                ev += [(t, 0x0E, 0x20 | BITS[p]), (t + hold, 0x0E, 0x20)]
                plan.append([p, b, t])
                t += hold + gap
    ev.append((t, 0x0E, 0x00))
    return mf.write_events([(round(a * mf.R), r, v) for a, r, v in ev], t + 0.2), plan


def slope(rate):
    rate = min(rate, 63)
    return 0.0 if rate < 4 else SLOPE * (4 + (rate & 3)) * 2 ** (rate >> 2)


def rate_of(r, kr, block):
    return 0 if r == 0 else 4 * r + (((block << 1) | (FNUM >> 8)) if kr else block >> 1)


T0 = np.array([0.0, 0.5, 1.0, 1.5])          # 頭の遅れの候補（ms）
DEPTH = np.array([3.0 * sl if sl < 15 else 45.0 for sl in range(16)])


def lines(t, dr, kr, block):
    """時刻 t（ms）の大きさ（dB）を、遅れ T0 × SL × 段の後（RR 0〜15 と EGT 1）の全部について"""
    a = slope(rate_of(dr, kr, block))
    tails = np.array([slope(rate_of(rr, kr, block)) for rr in range(16)] + [0.0])
    u = np.maximum(t[None, :] - T0[:, None], 0)                      # 遅れ × 時刻
    after = np.maximum(u[:, None, :] - (DEPTH / a)[None, :, None], 0)   # 遅れ × SL × 時刻
    first = -np.minimum(a * u[:, None, :], DEPTH[None, :, None])
    return first[:, :, None, :] - tails[None, None, :, None] * after[:, :, None, :]


def truncated(part, db, lsb):
    """包絡の大きさ db（0 が最大）の音の電力（dB）。チップの 8 ビットの切り捨てを含む"""
    a = 255 * 10 ** (np.floor(db / 0.375) * 0.375 / 20)
    p = sum(np.where(a * s >= 1, np.floor(a * s) + lsb, 0.0) ** 2 for s in STEPS[part]) / len(STEPS[part])
    return 10 * np.log10(p / 255 ** 2 + 1e-7)


def band_filter(x, rate, band):
    # 5 分の録音を半端な長さのまま変換すると 1 回に数十秒かかるので、2 のべきまで 0 を足す
    n = 1 << int(np.ceil(np.log2(len(x))))
    X = np.fft.rfft(x, n)
    f = np.fft.rfftfreq(n, 1 / rate)
    X[(f < band[0]) | (f >= band[1])] = 0
    return np.fft.irfft(X, n)[:len(x)]


def fit(curves, floor_db, part, lsb, volume=0):
    """curves: {ブロック: [(ms, dB, 誤差 dB)]}。[(誤差, DR, SL, RR, EG, KR)] を良い順に"""
    data = {}
    for b, rows in curves.items():
        r = np.array([q for q in rows if FIT_FROM_MS <= q[0] <= FIT_TO_MS and q[1] > floor_db and q[2] < 1.5])
        data[b] = (r[:, 0], r[:, 1], 1 / (r[:, 2] ** 2 + NOISE_DB ** 2))
    out = []
    n = sum(len(v[0]) for v in data.values())
    for kr in (0, 1):
        for dr in range(1, 16):
            total = np.zeros((16, 17))
            for b, (t, y, w) in data.items():
                d = y - truncated(part, lines(t, dr, kr, b) - 3.0 * volume, lsb)
                off = (d * w).sum(axis=-1, keepdims=True) / w.sum()
                total += (w * (d - off) ** 2).sum(axis=-1).min(axis=0)
            total /= max(n - 3 - len(data), 1)
            out += [(float(total[sl, q]), dr, sl, q % 16, int(q == 16), kr) for sl in range(16) for q in range(17)]
    return sorted(out), {b: len(v[0]) for b, v in data.items()}


def cut_notes(path, span=None, band=(40, 24000)):
    """録音から音ごとの波形を切り出す。{(楽器, ブロック): 音 × 標本}、標本化周波数、床の電力、頭の前の秒数"""
    wav = Path(path)
    meta = json.loads(wav.with_suffix(".notes.json").read_text(encoding="utf-8"))
    rate, x = hwcheck.read_wav(str(wav))
    x = np.asarray(x, dtype=float)
    x = x - np.median(x)
    x = band_filter(x, rate, (40, 24000))
    late_path = wav.with_suffix(".late.json")
    late = np.array([t for t, ms in json.loads(late_path.read_text(encoding="utf-8")) if ms > 1.5]) if late_path.exists() else np.array([])
    total = np.concatenate([[0.0], np.cumsum(x ** 2)])
    times = np.array([t for _, _, t in meta["plan"]])

    def gain(s):
        a = ((times + s) * rate).astype(int)
        n = int(0.003 * rate)
        a = np.clip(a, n, len(x) - n - 1)
        return float(np.median(np.log(total[a + n] - total[a] + 1e-12) - np.log(total[a] - total[a - n] + 1e-12)))
    shifts = mf.shift_range(wav, 0.25)
    shift = float(shifts[int(np.argmax([gain(s) for s in shifts]))])
    if band != (40, 24000):
        x = band_filter(x, rate, band)
    before = 0.01
    span = span or meta["hold"] + meta["gap"] - 0.02
    out = {}
    for p, b, t in meta["plan"]:
        if len(late) and np.abs(late - t).min() < 1e-3:
            continue
        i = int(round((t + shift - before) * rate))
        seg = x[i:i + int((before + span) * rate)]
        if len(seg) == int((before + span) * rate):
            out.setdefault((p, b), []).append(seg)
    quiet = x[int(0.1 * rate):int((LEAD + shift - 0.05) * rate)]
    return {k: np.array(v) for k, v in out.items()}, rate, float(np.mean(quiet ** 2)), before, shift, meta


def align(segs, rate, before, search=0.002):
    """音ごとの立ち上がり（自分の山の電力の 1 割に着いた所）で揃え直す。(揃えた波形, 頭の標本)"""
    n = max(1, int(0.0002 * rate))
    onsets = []
    for s in segs:
        p = np.convolve(s ** 2, np.ones(n) / n, mode="same")
        a = int((before - search) * rate)
        b = int((before + 0.006) * rate)
        onsets.append(a + int(np.argmax(p[a:] > 0.1 * p[a:b].max())))
    o = int(before * rate)
    return np.array([np.roll(s, o - k) for s, k in zip(segs, onsets)]), o


def curve(segs, rate, before, floor):
    """[(区間の真ん中 ms, dB, 電力の平均の誤差 dB)]"""
    y, o = align(segs, rate, before)
    rows = []
    for a, b in zip(EDGES_MS, EDGES_MS[1:]):
        i, j = o + int(a * rate / 1000), o + int(b * rate / 1000)
        if j > y.shape[1]:
            break
        p = (y[:, i:j] ** 2).mean(axis=1) - floor
        m = float(p.mean())
        rows.append(((a + b) / 2, m, float(p.std() / np.sqrt(len(p)))))
    top = max(m for _, m, _ in rows)
    return [(t, 10 * float(np.log10(max(m, 1e-13) / top)), 4.34 * e / max(m, 1e-13)) for t, m, e in rows], top


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="リズムの音を何十回も鳴らし、平均した大きさの移り方を読む")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--port", required=True)
    r.add_argument("--device", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--blocks", default="2,4,6")
    r.add_argument("--notes", type=int, default=40)
    r.add_argument("--hold", type=float, default=0.35)
    r.add_argument("--gap", type=float, default=0.15)
    r.add_argument("--parts", default="BD,SD,TOM,CYM,HH")
    r.add_argument("--volume", type=int, default=0)
    r.add_argument("--test", type=int, default=0)
    f = sub.add_parser("fit")
    f.add_argument("wav", nargs="+")
    f.add_argument("--parts", default="TOM,SD,HH,CYM")
    f.add_argument("--band", default="", help="楽器=低い方-高い方 を , で並べる")
    f.add_argument("--floor", type=float, default=-36.0, help="山からこれより小さい点は使わない（dB）")
    f.add_argument("--lsb", default="auto", help="切り捨てた値に足す端数（LSB）。auto なら候補の中で最も合うもの")
    f.add_argument("--shown", type=int, default=6)
    c = sub.add_parser("curve")
    c.add_argument("wav")
    c.add_argument("--json")
    args = ap.parse_args(argv)
    if args.cmd == "record":
        song, plan = make_song(args.parts.split(","), [int(b) for b in args.blocks.split(",")], args.notes, args.hold, args.gap, args.volume, args.test)
        wav = Path(args.out)
        wav.with_suffix(".notes.json").write_text(json.dumps({"plan": plan, "hold": args.hold, "gap": args.gap, "volume": args.volume, "test": args.test}),
                                                  encoding="utf-8")
        mf.record_if_needed(song, wav, args.port, args.device)
        print(f"{wav}: {len(plan)} notes, {song.time / mf.R:.0f} s")
        return 0
    if args.cmd == "fit":
        bands = dict(BAND, **{q.split("=")[0]: tuple(float(v) for v in q.split("=")[1].split("-")) for q in args.band.split(",") if q})
        for part in args.parts.split(","):
            for path in args.wav:
                segs, rate, floor, before, _, meta = cut_notes(path, band=bands[part])
                sys.stdout.flush()
                curves = {k[1]: curve(s, rate, before, floor)[0] for k, s in segs.items() if k[0] == part}
                tries = [(fit(curves, args.floor, part, q, meta["volume"]), q) for q in (LSB if args.lsb == "auto" else (float(args.lsb),))]
                (res, n), lsb = min(tries, key=lambda r: r[0][0][0][0])
                print(f"{part} {Path(path).name} band {bands[part][0]:g}-{bands[part][1]:g} Hz, {lsb:+.1f} LSB, points {n}", flush=True)
                for e, dr, sl, rr, eg, kr in res[:args.shown]:
                    print(f"    {e:7.2f}  DR {dr:2d} SL {sl:2d} " + ("EGT 1     " if eg else f"EGT 0 RR {rr:2d}") + f" KSR {kr}")
        return 0
    segs, rate, floor, before, shift, meta = cut_notes(args.wav)
    print(f"{args.wav}: shift {shift:.4f} s, floor {10 * np.log10(floor):.1f} dBFS")
    res = {}
    for (p, b), s in segs.items():
        rows, top = curve(s, rate, before, floor)
        res[f"{p}{b}"] = {"curve": rows, "top": top, "n": len(s)}
        pick = [min(rows, key=lambda q: abs(q[0] - t)) for t in (0.25, 1, 2, 4, 8, 15, 25, 50, 100, 200, 300, 345, 375)]
        print(f"  {p:3s} b{b} n {len(s):2d} top {10 * np.log10(top):6.1f} dBFS: " + " ".join(f"{q[0]:.0f}ms {q[1]:.1f}" for q in pick))
    if args.json:
        Path(args.json).write_text(json.dumps(res), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
