"""リズムの HH・SD・CYM・TOM の立ち上がりの速さ（AR）を、小さい TOM を時刻の目印にして測る。

    py analysis/rhythmrise.py record --port P --device N --out REC.wav [--notes 32]
    py analysis/rhythmrise.py read REC.wav [REC2.wav ...]

書き込みから音の頭までの時間は音ごとに 1ms ほど揺れるので、楽器だけを鳴らして自分の立ち上がりで揃えると、遅い AR も速く見える。ここでは、ch8 の TOM
（ブロック 5 の 4.4kHz の正弦波）を、同じ 1 回の書き込みで一緒にキーオンし、TOM の位相で揃えてから、TOM だけの音の平均を引く。残りが楽器の波形になる。
TEST の b1 で雑音を止めるので、HH・SD・CYM の値は決まった段の間だけを動き、音をまたいだ分位がエンベロープになる。
TOM の位相だけでは、キーオンの時刻に 1 周期（0.23ms）ごとの取り違えが残る。候補を全部並べ、TOM と SD の外れの和が最も小さい所を採る。この 2 つは段の形が
単純で、外れが値の違いだけで決まる（キーオンの時刻の分かる模型の描画で、全部の楽器の和では 1 周期早い所が選ばれ、TOM と SD だけなら正しい所が選ばれた）。
比べる相手は、同じ速さの式で動くユーザー音色の正弦波（modelhead.render）の包絡。録音の経路のコンデンサの分も掛ける。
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
import modelhead as mh  # noqa: E402
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import voicefit as vf  # noqa: E402

BITS = {"SD": 0x08, "TOM": 0x04, "CYM": 0x02, "HH": 0x01}
TOM_BLOCK, TOM_VOLUME, TOM_MULT = 5, 6, 5
# (楽器, ブロック)。CYM は TOM と同じ ch8 なので、TOM と同じブロックになる
CASES = [("SD", 0), ("SD", 3), ("HH", 3), ("CYM", TOM_BLOCK), ("TOM", 0)]
KEY, HOLD = 0.12, 0.02                        # 1 音の枠の頭から（秒）
PERIOD = vf.EG_TICK / mf.RATE
# 包絡の取り方：(分位, 符号)。SD は半分の音が大きい負の段に居る。HH は小さい正の段と大きい負の段を行き来する。CYM は正負の同じ大きさの段なので絶対値
READ = {"SD": [("", 0.25, -1)], "HH": [("+", 0.85, 1), ("-", 0.12, -1)], "CYM": [("", 0.5, 0)]}
ARS = range(8, 16)
GRID_MS = {"SD": np.arange(0, 1.0, 0.05), "HH": np.arange(0, 1.0, 0.05), "CYM": np.arange(0, 3.0, 0.1)}
SINE = dict({n: 0 for n in op.FIELDS}, **{"M.TL": 63, "M.AR": 15, "M.DR": 15, "M.SL": 15, "M.RR": 15, "C.DR": 8, "C.SL": 10, "C.RR": 7})


def song(notes, jitter=0.0):
    """jitter は、キーオンを音ごとに遅らせる幅（秒）。SD の段は、止めずに回り続ける ch7 の位相で決まる。模型では音の間隔がちょうど周期の倍数になり、
    全部の音が同じ段に当たるので、模型を鳴らすときは位相をばらけさせる"""
    rng = np.random.default_rng(2)
    lo, hi = mf.FNUM & 0xFF, mf.FNUM >> 8
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00)] + [(0, i, v) for i, v in enumerate(op.encode(vf.KILL))]
    plan = []
    for n in range(notes * len(CASES)):
        part, b = CASES[n % len(CASES)]
        t = mf.HW_LEAD + n * PERIOD
        at = lambda s: round((t + s) * mf.R)     # noqa: E731,B023
        # 前の音は、旋律に戻して KILL の音で底まで落とす。速さの上がる高いブロックで鳴らす
        ev += [(at(0), 0x0E, 0x00)] + [(at(0), 0x30 + c, 0x0F) for c in (7, 8)] + [(at(0), 0x10 + c, lo) for c in (7, 8)]
        ev += [(at(0.004), 0x20 + c, 0x10 | (7 << 1) | hi) for c in (7, 8)] + [(at(0.030), 0x20 + c, (7 << 1) | hi) for c in (7, 8)]
        ev += [(at(0.045), 0x27, (b << 1) | hi), (at(0.045), 0x28, (TOM_BLOCK << 1) | hi)]
        ev += [(at(0.045), 0x36, 0x0F), (at(0.045), 0x37, 0x00), (at(0.045), 0x38, TOM_VOLUME << 4), (at(0.045), 0x0E, 0x20)]
        on = at(KEY + jitter * rng.random())
        ev += [(on, 0x0E, 0x20 | BITS["TOM"] | BITS[part]), (on + round(HOLD * mf.R), 0x0E, 0x20)]
        plan.append((part, b, on / mf.R))
    end = plan[-1][2] + 0.2
    return mf.write_events(ev + [(round(end * mf.R), 0x0E, 0x00), (round(end * mf.R), 0x0F, 0x00)], end), plan


def shifted(q, d):
    """q を d 標本（端数つき）早める"""
    return np.fft.irfft(np.fft.rfft(q) * np.exp(2j * np.pi * np.fft.rfftfreq(len(q)) * d), len(q))


def highpass(m, rate, f=1500):
    M = np.fft.rfft(m)
    M[np.fft.rfftfreq(len(m), 1 / rate) < f] = 0
    return np.fft.irfft(M, len(m))


def load(wav):
    """録音を音ごとに切り、TOM の位相で揃える。(音 × 標本, 楽器とブロックの名前, 標本化周波数, TOM の粗い頭)"""
    wav = Path(wav)
    plan = [tuple(p) for p in json.loads(wav.with_suffix(".notes.json").read_text(encoding="utf-8"))]
    late = wav.with_suffix(".late.json")
    if late.exists():
        bad = np.array([t for t, ms in json.loads(late.read_text(encoding="utf-8")) if ms > vf.LATE_KEY] or [-1.0])
        plan = [p for p in plan if np.abs(bad - p[2]).min() > 1e-3]
    rate, x = mh.RATE, mh.read_chip(wav)
    total = np.concatenate([[0.0], np.cumsum(x ** 2)])
    T = np.array([p[2] for p in plan])

    def g(q):
        return total[((T + q) * rate).astype(int)]
    # 隣の音に合わないよう、音の間隔より狭く探す
    s = max(mf.shift_range(wav), key=lambda q: np.median(np.log(g(q + 0.003) - g(q) + 1e-12) - np.log(g(q) - g(q - 0.003) + 1e-12)))
    pre, span = int(0.010 * rate), int(0.030 * rate)
    seg = np.array([x[int((t + s) * rate) - pre:int((t + s) * rate) + span] for t in T])
    seg -= seg[:, :int(0.004 * rate)].mean(axis=1, keepdims=True)
    names = np.array([f"{p}{b}" for p, b, _ in plan])
    f0 = TOM_MULT * mf.FNUM * mf.RATE / 2 ** (19 - TOM_BLOCK)
    per = rate / f0
    z = seg * np.exp(-2j * np.pi * f0 * np.arange(seg.shape[1]) / rate)
    k = 2 * int(round(per))
    ker = np.hanning(2 * k + 1)
    env = np.abs(np.array([np.convolve(q, ker / ker.sum(), mode="same") for q in z]))
    top = np.median(env[:, pre + int(0.004 * rate):pre + int(0.006 * rate)], axis=1)
    coarse = np.array([pre - 60 + np.argmax(q[pre - 60:pre + 200] > 0.5 * t) for q, t in zip(env, top)], dtype=float)
    tom = np.flatnonzero(names == "TOM0")
    a, b = int(0.003 * rate), int(0.014 * rate)
    ph = np.array([np.angle(q[int(c) + a:int(c) + b].sum()) for q, c in zip(z, coarse)])
    d = -(ph - ph[tom[0]]) / (2 * np.pi) * per
    d += per * np.round((coarse - coarse[tom[0]] - d) / per)
    return np.array([shifted(q, v) for q, v in zip(seg, d)]), names, rate, int(coarse[tom[0]])


def envelope(ar, block, n=120, head=0.0045):
    """AR だけを変えた正弦波の、模型の平均の包絡（経路のコンデンサつき）と標本化周波数。正弦波を、キーオンで 0 に戻る位相の正弦で割って取る"""
    mult = 8 if block == 0 else 1
    y, rate = mh.render([dict(SINE, **{"C.AR": ar, "C.ML": mult})] * n, block, head, seed=ar * 10 + block)
    y = y - y[:, :60].mean(axis=1, keepdims=True)
    w = 2 * np.pi * mult * mf.FNUM * mf.RATE / 2 ** (19 - block) / rate
    t = np.arange(y.shape[1]) - int(mh.BEFORE * rate)

    def uneven(lag):
        s = np.sin(w * (t - lag))
        ok = (np.abs(s) > 0.3) & (t > 0.6 * t[-1])
        r = np.abs(y[:, ok] / s[ok])
        return r.std() / r.mean()
    lag = min(np.arange(-4, 12, 0.25), key=uneven)
    s = np.sin(w * (t - lag))
    e = np.where(np.abs(s) > 0.12, np.abs(y / np.where(s == 0, 1, s)), np.nan)
    e[:, t < lag] = 0
    i = np.arange(y.shape[1])
    for q in e:
        bad = np.isnan(q)
        q[bad] = np.interp(i[bad], i[~bad], q[~bad])
    return mh.couple(np.minimum(e / np.abs(y).max(), 1.1), rate).mean(axis=0), rate


def read(wav, env, toms, model_rate):
    y, names, rate, c0 = load(wav)
    mean = y[names == "TOM0"].mean(axis=0)
    own = y[names == "TOM0"] - mean
    w = slice(c0 - 10, c0 + 400)
    print(f"{wav}: TOM alone, note against the mean {10 * np.log10((own[:, w] ** 2).mean() / (mean[w] ** 2).mean()):.1f} dB")
    hp = highpass(mean, rate)
    n0 = mh.BEFORE * rate
    per = rate / (TOM_MULT * mf.FNUM * mf.RATE / 2 ** (19 - TOM_BLOCK))
    a, L = c0 + int(0.002 * rate), int(0.004 * rate)

    def scaled(t, zero):
        e = np.interp(np.arange(a, a + L) - zero + n0, np.arange(len(t)), t)
        return (e * hp[a:a + L]).sum() / (e * e).sum(), e

    def tail(zero):
        g, e = scaled(toms[15], zero)
        return ((hp[a:a + L] - g * e) ** 2).sum() if g < 0 else np.inf       # リズムの出口は旋律と向きが逆
    z0 = min(np.arange(c0 - per, c0, 0.1), key=tail)
    table = []
    for k in (-2, -1, 0, 1, 2):
        zero = z0 + k * per
        h = np.arange(int(zero - 5), int(zero + 0.0012 * rate))
        tom = []
        for ar, t in toms.items():
            e = scaled(t, zero)[0] * np.interp(h - zero + n0, np.arange(len(t)), t)
            tom.append((100 * float(np.sqrt(((hp[h] - e) ** 2).sum() / (hp[h] ** 2).sum())), ar))
        rows = [("TOM", sorted(tom))]
        for part, b in CASES[:-1]:
            q = y[names == f"{part}{b}"] - mean
            for tag, quant, sign in READ[part]:
                v = []
                for c in GRID_MS[part]:
                    i = int(round(zero + c * 1e-3 * rate))
                    u = q[:, i:i + 4]
                    v.append(np.quantile(np.abs(u), quant) if sign == 0 else sign * np.quantile(u.mean(axis=1) if part == "SD" else u, quant))
                v = np.array(v)
                fits = []
                for ar in ARS:
                    m = env[ar, b]
                    e = np.interp(int(mh.BEFORE * model_rate) + (GRID_MS[part] * 1e-3 + 1.5 / rate) * model_rate, np.arange(len(m)), m)
                    g = max((e * v).sum() / (e * e).sum(), 0)
                    fits.append((100 * float(np.sqrt(((v - g * e) ** 2).sum() / (v ** 2).sum())), ar))
                rows.append((f"{part}{tag} b{b}", sorted(fits)))
        table.append((sum(f[0][0] for n, f in rows if n.startswith(("TOM", "SD"))), zero, rows))
    best = min(table)
    for total, zero, rows in table:
        print(("* " if zero == best[1] else "  ") + f"key-on at sample {zero:6.1f}, TOM and SD {total:4.0f}%: "
              + "  ".join(f"{n} AR {f[0][1]} ({f[0][0]:.0f}%, next {f[1][1]} {f[1][0]:.0f}%)" for n, f in rows))


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="リズムの音の AR を、TOM を時刻の目印にして測る")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--port", required=True)
    r.add_argument("--device", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--notes", type=int, default=32, help="楽器とブロックの組ごとの音の数")
    r.add_argument("--jitter", type=float, default=0.0, help="キーオンを音ごとに遅らせる幅（秒）。模型を鳴らすときは 0.04")
    c = sub.add_parser("read")
    c.add_argument("wav", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "record":
        sg, plan = song(args.notes, args.jitter)
        wav = Path(args.out)
        wav.with_suffix(".notes.json").write_text(json.dumps(plan), encoding="utf-8")
        mf.record_if_needed(sg, wav, args.port, args.device)
        print(f"{wav}: {len(plan)} notes, {sg.time / mf.R:.0f} s")
        return 0
    kinds = {mf.from_model(w) for w in args.wav}
    if len(kinds) > 1:
        raise SystemExit("read the chip's recordings and the model's renderings separately")
    if kinds == {True}:
        mh.COUPLING = ()                       # 模型の描画は録音の経路を通っていない
    env, toms, rate = {}, {}, None
    for b in sorted({b for p, b in CASES if p != "TOM"}):
        for ar in ARS:
            env[ar, b], rate = envelope(ar, b)
    for ar in range(11, 16):
        t, _ = mh.render([dict(SINE, **{"C.ML": TOM_MULT, "C.AR": ar, "C.SL": 5, "C.RR": 9})] * 60, TOM_BLOCK, 0.010, seed=3)
        toms[ar] = highpass(mh.resample(t - t[:, :60].mean(axis=1, keepdims=True), rate).mean(axis=0), mh.RATE)
    for w in args.wav:
        read(w, env, toms, rate)
    return 0


if __name__ == "__main__":
    sys.exit(main())
