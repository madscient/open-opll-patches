"""固定の速さ（SUS で離した解放の RS 5、EGT 0 で離した解放の RR 7、キーオンの直前の消音 DP）に KSR が足されるかを、実チップで測る。

    py analysis/fixedrate.py make OUT.vgm
    py analysis/fixedrate.py analyze REC.wav
    py analysis/fixedrate.py model --engine ENGINE.dll    # 同じ曲を模型で描いて同じ解析をかける（解析の確かめ）

ch0 のユーザー音色のキャリアだけを鳴らす（モジュレータは AR = 0・TL = 63）。キャリアは AR 15・DR 0・SL 0、F-Num 290、音量 0。
1 部（(a)・(b)）: KSR 1 で、ブロック 2・6 ごとに 4 通り（aA: EGT 1・RR 0・SUS 1、aB: EGT 1・RR 5・SUS 0、bA: EGT 0・RR 0・SUS 0、
bB: EGT 1・RR 7・SUS 0）を HOLD 秒鳴らして離し、REL 秒の解放の傾き（dB/秒）を測る。
2 部（(c)）: EGT 1・RR 0 で鳴らして離し、DP_OFF 秒後にもう一度キーオンして、消音で落ちる傾き（dB/ms）と長さを測る。KSR 1・0 と
ブロック 0・4 の 4 通りを DP_REPEAT 回ずつ。ブロック 0 の F-Num 290 は 27.5Hz で、数 ms の落ち込みが波の 1 周期より短いので、キャリアの
MULT を上げる（ブロック 0 は 15 で 412Hz）。ブロック 4 の KSR 1 の消音は約 2ms の見込みなので、MULT 8（3520Hz）にする。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harness"))
import hwcheck  # noqa: E402
import opllpatch as op  # noqa: E402
import vgm  # noqa: E402

R = vgm.VGM_RATE
FNUM = 290
LEAD, HOLD, REL = 0.5, 0.5, 4.0
DP_ON, DP_OFF, DP_HOLD, DP_GAP, DP_REPEAT = 0.3, 0.3, 0.3, 0.5, 3
BASE = {name: 0 for name in op.FIELDS}
BASE.update({"M.TL": 63, "M.AR": 0, "C.AR": 15, "C.DR": 0, "C.SL": 0, "C.ML": 1})
KILL = dict(BASE, **{"C.EG": 1, "C.RR": 15})
RATE_CASES = [(blk, name, egt, rr, sus) for blk in (2, 6)
              for name, egt, rr, sus in (("aA", 1, 0, 1), ("aB", 1, 5, 0), ("bA", 0, 0, 0), ("bB", 1, 7, 0))]
DP_CASES = [(kr, blk, ml) for kr in (1, 0) for blk, ml in ((0, 15), (4, 8))]
FIT_TOP, FIT_BOTTOM = 3.0, 35.0     # 解放・消音の傾きは、離す前の大きさから -3dB〜-35dB（床の 8dB 上まで）で当てる
ON_DB = 20
SEG_BELOW_PEAK = 40
DIP_FIND, DIP_FIT = 20.0, 25.0


def key_reg(blk, sus, on):
    return (sus << 5) | (on << 4) | (blk << 1) | (FNUM >> 8)


def make_song():
    ev = [(0, 0x10, FNUM & 0xFF), (0, 0x30, 0x00), (0, 0x20, key_reg(0, 0, 0))]
    t = LEAD
    for blk, _, egt, rr, sus in RATE_CASES:
        pre = round((t - 0.1) * R)
        ev += [(pre, i, v) for i, v in enumerate(op.encode(dict(BASE, **{"C.KR": 1, "C.EG": egt, "C.RR": rr})))]
        ev += [(pre, 0x20, key_reg(blk, sus, 0)), (round(t * R), 0x20, key_reg(blk, sus, 1)),
               (round((t + HOLD) * R), 0x20, key_reg(blk, sus, 0))]
        kill = round((t + HOLD + REL - 0.2) * R)
        ev += [(kill, i, v) for i, v in enumerate(op.encode(KILL))] + [(kill, 0x20, key_reg(blk, 0, 0))]
        t += HOLD + REL
    for kr, blk, ml in DP_CASES:
        for _ in range(DP_REPEAT):
            pre = round((t - 0.1) * R)
            ev += [(pre, i, v) for i, v in enumerate(op.encode(dict(BASE, **{"C.KR": kr, "C.EG": 1, "C.RR": 0, "C.ML": ml})))]
            ev += [(pre, 0x20, key_reg(blk, 0, 0)), (round(t * R), 0x20, key_reg(blk, 0, 1)),
                   (round((t + DP_ON) * R), 0x20, key_reg(blk, 0, 0)),
                   (round((t + DP_ON + DP_OFF) * R), 0x20, key_reg(blk, 0, 1)),
                   (round((t + DP_ON + DP_OFF + DP_HOLD) * R), 0x20, key_reg(blk, 0, 0))]
            kill = round((t + DP_ON + DP_OFF + DP_HOLD + 0.05) * R)
            ev += [(kill, i, v) for i, v in enumerate(op.encode(KILL))]
            t += DP_ON + DP_OFF + DP_HOLD + DP_GAP
    ev.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", hwcheck.CLOCK)
    for tt, reg, val in ev:
        w.wait(tt - w.time)
        w.write(reg, val)
    w.wait(round((t + 0.5) * R) - w.time)
    return w


def envelope_db(x):
    """ヒルベルト変換の包絡（dB）"""
    n = len(x)
    spec = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1
    h[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        h[n // 2] = 1
    return 20 * np.log10(np.abs(np.fft.ifft(spec * h)) + 1e-9)


def segments(env, rate, floor_db, min_len, join):
    """床 + ON_DB と最大 - SEG_BELOW_PEAK の高い方より上の区間（標本の番号）。join 秒より短い途切れはつなぐ。模型の無音は -112dB で、
    EG が下りきった音（最大の約 48dB 下）がそれより十分上に残るので、床だけで切ると音がつながる"""
    on = env > max(floor_db + ON_DB, float(env.max()) - SEG_BELOW_PEAK)
    edges = np.flatnonzero(np.diff(on.astype(int))) + 1
    bounds = np.concatenate([[0], edges, [len(on)]])
    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if not on[a]:
            continue
        if segs and a - segs[-1][1] < join * rate:
            segs[-1][1] = b
        else:
            segs.append([a, b])
    return [(a, b) for a, b in segs if b - a >= min_len * rate]


def fit_slope(env, rate, i0, i1, top, floor_db):
    """i0 からの下り（top は下る前の大きさ）を、top - FIT_TOP 〜 max(top - FIT_BOTTOM, 床 + 8) で直線に当てて dB/秒 を返す"""
    lo = max(top - FIT_BOTTOM, floor_db + 8)
    seg = env[i0:i1]
    a = np.flatnonzero(seg < top - FIT_TOP)
    b = np.flatnonzero(seg < lo)
    if not len(a) or not len(b) or b[0] - a[0] < 5:
        return None, None
    idx = np.arange(a[0], b[0])
    t = idx / rate
    k, c = np.polyfit(t, seg[idx], 1)
    resid = float(np.sqrt(np.mean((seg[idx] - (k * t + c)) ** 2)))
    return float(k), resid


def smooth(env, n):
    return np.convolve(env, np.ones(n) / n, mode="same")


def analyze(rate, x, log):
    x = x - np.median(x)
    env = envelope_db(x)
    floor_db = float(np.percentile(env, 5))
    log(f"floor {floor_db:.1f} dB (5th percentile of the envelope)")
    segs = segments(smooth(env, int(0.005 * rate)), rate, floor_db, 0.2, 0.05)
    n_rate, n_dp = len(RATE_CASES), len(DP_CASES) * DP_REPEAT
    if len(segs) != n_rate + n_dp:
        log(f"found {len(segs)} segments, expected {n_rate + n_dp}; stop")
        return None
    out = {"rate": [], "dp": []}
    for (blk, name, egt, rr, sus), (a, b) in zip(RATE_CASES, segs[:n_rate]):
        sm = smooth(env, int(0.02 * rate))
        # 傾きを当てる包絡の平滑は波の 1 周期（1〜5ms）。20ms の平滑は速い解放（1000dB/秒台）の傾きを鈍らせる
        period = 1 / (440 * 2 ** (blk - 4))
        fine = smooth(env, max(1, int(min(0.005, max(0.001, period)) * rate)))
        level = float(np.median(sm[a + int(0.1 * rate):a + int(0.4 * rate)]))
        after = np.flatnonzero(sm[a + int(0.1 * rate):b] < level - 1.0)
        rel = a + int(0.1 * rate) + int(after[0]) if len(after) else None
        hold_slope = float(np.polyfit(np.arange(a + int(0.1 * rate), rel - int(0.02 * rate)) / rate,
                                      sm[a + int(0.1 * rate):rel - int(0.02 * rate)], 1)[0]) if rel else None
        if rel:
            # 20ms の平滑で見つけた離した時刻は、平滑の半分だけ遅れうる
            rel = max(a, rel - int(0.02 * rate))
        k, resid = fit_slope(fine, rate, rel, b, level, floor_db) if rel else (None, None)
        log(f"block {blk} {name} (EGT {egt}, RR {rr}, SUS {sus}): onset {a / rate:.3f} s, key-off seen {None if rel is None else round((rel - a) / rate, 3)} s "
            f"after onset, level while held {level:.1f} dB (slope {hold_slope if hold_slope is None else round(hold_slope, 2)} dB/s), "
            f"release {k if k is None else round(k, 1)} dB/s (fit rms {resid if resid is None else round(resid, 2)} dB)")
        out["rate"].append({"block": blk, "case": name, "onset": a / rate, "level": level, "hold_slope": hold_slope,
                            "release": k, "fit_rms": resid})
    cases = [c for c in DP_CASES for _ in range(DP_REPEAT)]
    for (kr, blk, ml), (a, b) in zip(cases, segs[n_rate:]):
        # 消音の落ち込み: 鳴らしている間の大きさから DIP_FIND dB 下がった所を見つけ、その手前の大きさ（pre）から 1dB 下がり始めた所を始まり、
        # アタック（AR 15）で pre - 6dB まで戻った所を終わりとする。傾きは pre - 3 〜 pre - DIP_FIT dB で当てる
        held = float(np.median(env[a + int(0.1 * rate):a + int(0.25 * rate)]))
        lo = a + int(0.1 * rate)
        deep = np.flatnonzero(env[lo:b] < held - DIP_FIND)
        if not len(deep):
            log(f"KSR {kr} block {blk} (MULT {ml}): onset {a / rate:.3f} s, no dip found")
            out["dp"].append({"ksr": kr, "block": blk, "mult": ml, "held": held})
            continue
        i20 = lo + int(deep[0])
        pre = float(np.median(env[i20 - int(0.08 * rate):i20 - int(0.02 * rate)]))
        above = np.flatnonzero(env[:i20] >= pre - 1.0)
        start = int(above[-1]) if len(above) else i20
        back = np.flatnonzero(env[i20:b] >= pre - 6.0)
        rise = i20 + int(back[0]) if len(back) else b
        ibot = start + int(np.argmin(env[start:rise]))
        k, resid = fit_slope(env, rate, start, ibot + 1, pre, pre - DIP_FIT - 8)
        depth = pre - float(env[ibot])
        t48 = None if not k else 48.0 / -k * 1000
        seen = 1000 * (rise - start) / rate
        log(f"KSR {kr} block {blk} (MULT {ml}): onset {a / rate:.3f} s, held {held:.1f} dB, before 2nd key-on {pre:.1f} dB, "
            f"drop {k if k is None else round(k / 1000, 2)} dB/ms (fit rms {resid if resid is None else round(resid, 2)}) -> 0-48dB "
            f"{t48 if t48 is None else round(t48, 2)} ms; seen dip {seen:.2f} ms (bottom {depth:.1f} dB down)")
        out["dp"].append({"ksr": kr, "block": blk, "mult": ml, "held": held, "pre": pre, "slope_db_per_ms": None if k is None else k / 1000,
                          "t48_ms": t48, "seen_ms": seen, "depth": depth})
    return out


def fill_write_gaps(x):
    """NukedEngine は書き込みのたびに 8 標本の 0 を出す。模型にかけるときだけ、6〜80 標本（書き込み 10 回ぶんまで）続く 0 を
    両隣からの直線で埋める。それより長い 0 は本当の無音"""
    x = x.copy()
    zero = x == 0.0
    edges = np.flatnonzero(np.diff(zero.astype(int))) + 1
    bounds = np.concatenate([[0], edges, [len(x)]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        if zero[a] and 6 <= b - a <= 80 and a > 0 and b < len(x):
            x[a:b] = np.linspace(x[a - 1], x[b], b - a + 2)[1:-1]
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description="固定の速さに KSR が足されるかを測る")
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("out")
    an = sub.add_parser("analyze")
    an.add_argument("rec")
    md = sub.add_parser("model")
    md.add_argument("--engine", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "make":
        make_song().save(args.out)
        return 0
    if args.cmd == "analyze":
        rate, x = hwcheck.read_wav(args.rec)
    else:
        import vgm2wav
        song = vgm.read(make_song().to_bytes(), "YM2413")
        rate, left, _ = vgm2wav.render(song, args.engine, "OPLL", rate=hwcheck.CLOCK // 72)
        x = fill_write_gaps(np.array(left, dtype=float))
    return 0 if analyze(rate, x, print) is not None else 1


if __name__ == "__main__":
    sys.exit(main())
