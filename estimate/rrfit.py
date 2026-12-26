"""内蔵音色のキャリアの解放の速さ（RR と EGT）を、離した後の大きさの傾きで当てる。

    py estimate/rrfit.py truth --seed S --truths 1,...,8 --engine DLL                          # 模型の乱数の正解で確かめる
    py estimate/rrfit.py hwtruth --seed S --truths 1,...,8 --engine DLL --port COMn --device N --out REC.wav
    py estimate/rrfit.py rom --engine DLL --port COMn --device N --out REC.wav [--patches 1,...,15]

キャリアは離すと、EGT 1 なら RR、EGT 0 なら RR によらず速さ 7 で下がり（SUS は立てない）、モジュレータは離すと止まる。離した後の
出力の大きさはキャリアのエンベロープだけで下がり、dB で直線になる。音色を LFO を止めて（TEST の b1）ブロック 4 で HOLD 秒押し、離して
REL 秒の傾き（dB/秒）を測り、キャリアだけのユーザー音色（EGT 1、RR 0〜15、KSR 0・1）を模型で同じ形に描いた傾きと比べる。RR が 1 違うと
速さは 2 倍違う。押している間の終わりの傾きも出す（EGT 0 の音色は、SL に着いた後の持続の段で RR で下がる）。
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "harness"))
import hwcheck  # noqa: E402
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

R = vgm.VGM_RATE
BLOCK = 4
REPEAT = 2
HOLD, REL, GAP = 2.0, 2.0, 0.3
DROP = 20.0              # 離した時の大きさからこれだけ下までを傾きに使う（模型と実チップで同じ幅にする）
ABOVE_FLOOR = 15.0       # 雑音の床からこれだけ上までを傾きに使う
TOL_LOG2 = 0.25          # 傾きの比（log2）の許す差。RR が 1 違うと 1
SILENT_BELOW = 40.0
# 模型の傾きがこれより急な候補ばかりなら「速い」として RR を決めない（窓 4.5ms でにじんで頭打ちになり、KSR 0 の RR 11〜15 が
# −3200〜−8800dB/秒に詰まる。正解の AR 14・KSR 1 を集合から外した。模型の乱数の正解）
FAST_SLOPE = -3000.0
DAMP = op.encode(dict(mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63}))


def rr_song(voices, hold=HOLD, rel=REL, gap=GAP, repeat=REPEAT, kill_egt=False):
    """voices（dict はユーザー音色、int は内蔵音色の番号）を repeat 回ずつ、押して hold 秒、離して rel 秒鳴らす。rel 秒の後は、解放の遅い
    音でも次の音に残らないよう、ユーザー音色は RR を 15 に、内蔵音色は RR 15 のユーザー音色 DAMP に替える。返すのは曲と、音ごとの
    (キーオンの予定の時刻, 離す予定の時刻)"""
    key = (BLOCK << 1) | (mf.FNUM >> 8)
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF), (0, 0x30, 0x00), (0, 0x20, key)]
    ev += [(0, i, val) for i, val in enumerate(DAMP)]
    t = mf.HW_LEAD
    nominal = []
    for v in voices:
        for _ in range(repeat):
            # 音色を書く時刻は、前の音を消す書き込み（kill）より後にする。間隔を詰めた模型の曲で、kill が次の音色の後に来て、
            # 次の音色の SL・RR を前の音色の値で上書きしていた（drfit の候補の SL が 1 段ずれた）
            pre = round((t - min(0.1, gap / 2)) * R)
            on, off, kill = round(t * R), round((t + hold) * R), round((t + hold + rel) * R)
            if isinstance(v, dict):
                ev += [(pre, i, val) for i, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
                # kill_egt: キャリアの EGT も 1 にする。EGT 0 のキャリアは離すと RR によらず速さ 7 で下がり、RR 15 だけでは消えず、
                # 間隔を詰めた模型の曲で次の音の立ち上がりを乱した（drfit の候補）。録音の曲は変えないので既定では書かない
                fast = op.encode(dict(v, **{"M.RR": 15, "C.RR": 15}, **({"C.EG": 1} if kill_egt else {})))
                ev += [(kill, 6, fast[6]), (kill, 7, fast[7])] + ([(kill, 1, fast[1])] if kill_egt else [])
            else:
                ev += [(pre, i, val) for i, val in enumerate(DAMP)] + [(pre, 0x30, v << 4), (kill, 0x30, 0x00)]
            ev += [(on, 0x20, 0x10 | key), (off, 0x20, key)]
            nominal.append((on / R, off / R))
            t += hold + rel + gap
    ev.append((round(t * R), 0x0F, 0x00))
    return mf.write_events(ev, t), nominal


def level(x, rate, a, b, hop_s=0.001):
    """標本 a〜b の、220Hz の 1 周期の窓（MULT ½ の音も線が 220Hz おきに並ぶ）の、平均を引いた分散（dB）を hop_s 秒ごと。時刻は a から"""
    n = int(round(rate / 220.0))
    hop = max(1, int(hop_s * rate))
    seg = x[a:b + n]
    c1 = np.concatenate([[0], np.cumsum(seg)])
    c2 = np.concatenate([[0], np.cumsum(seg ** 2)])
    s = np.arange(0, len(seg) - n, hop)
    mean = (c1[s + n] - c1[s]) / n
    p = np.maximum((c2[s + n] - c2[s]) / n - mean ** 2, 0)
    return (s + n / 2) / rate, 10 * np.log10(p + 1e-20)


def measure(x, rate, t_on, t_off, floor, hold=HOLD, rel=REL):
    """1 つの音の、押している間の終わり 0.8 秒の傾きと、離した後の傾き（dB/秒）。離した後は 0.1ms ごとの大きさで、離した時の大きさから
    3dB 下に着いた時刻と、DROP dB 下（雑音の床から ABOVE_FLOOR 上より深くはしない）に着いた時刻の差から傾きを出す。DROP まで着かなければ、
    3dB 下からの直線の当てはめ。3dB も下がらなければ 0（解放の速さ 0）。窓（4.5ms）でにじむ速い解放は、模型も同じ窓でにじむ。
    1ms ごとの直線の当てはめでは、RR 10 以上が 30dB 下がるまでの点が足りなかった（模型の乱数の正解）"""
    a, b = int((t_off - 0.8) * rate), int((t_off - 0.05) * rate)
    ts, ls = level(x, rate, a, b)
    sustain = float(np.polyfit(ts, ls, 1)[0]) if len(ts) > 10 else None
    l0 = float(np.median(ls[-50:])) if len(ls) >= 50 else None
    # 押している間に消えた音（EGT 0 で持続の段が RR で下がりきった音）は、離した後が測れない。模型の床は無音で効かないので、押している
    # 間の最大から SILENT_BELOW 下がっていれば使わない（使うと「3dB も下がらない」で RR 0 と外した。模型の乱数の正解）
    _, lk = level(x, rate, int((t_on + 0.005) * rate), b)
    peak = float(lk.max()) if len(lk) else -math.inf
    if l0 is None or l0 < floor + ABOVE_FLOOR + 6 or l0 < peak - SILENT_BELOW:
        return {"sustain": sustain, "release": None, "start_db": l0, "span": 0.0}
    tr, lr = level(x, rate, int((t_off - 0.005) * rate), int((t_off + rel - 0.05) * rate), hop_s=0.0001)
    drop = min(DROP, l0 - (floor + ABOVE_FLOOR))

    def cross(d):
        i = np.flatnonzero(lr < l0 - d)
        return float(tr[i[0]]) if len(i) else None

    t3, td = cross(3.0), cross(drop)
    if t3 is None:
        return {"sustain": sustain, "release": 0.0, "start_db": l0, "span": 0.0}
    if td is not None and td > t3:
        return {"sustain": sustain, "release": -(drop - 3.0) / (td - t3), "start_db": l0, "span": td - t3}
    sel = (tr >= t3) & (lr > floor + ABOVE_FLOOR)
    if sel.sum() < 20:
        return {"sustain": sustain, "release": None, "start_db": l0, "span": 0.0}
    return {"sustain": sustain, "release": float(np.polyfit(tr[sel], lr[sel], 1)[0]), "start_db": l0, "span": float(tr[sel][-1] - t3)}


def floor_db(x, rate):
    w = int(0.01 * rate)
    k = len(x) // w
    return float(np.percentile(20 * np.log10(np.sqrt(np.mean(x[:k * w].reshape(k, w) ** 2, axis=1)) + 1e-12), 10))


def carrier_voice(rr, ksr):
    return dict(mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63, "M.AR": 0,
                                 "C.KR": ksr, "C.RR": rr, "C.EG": 1})


def cand_table(engine):
    """キャリアだけのユーザー音色（EGT 1）の (RR, KSR) ごとの、離した後の傾き（dB/秒）。押す 0.3 秒、離して REL 秒"""
    keys = [(rr, ksr) for ksr in (0, 1) for rr in range(16)]
    song, nominal = rr_song([carrier_voice(*k) for k in keys], hold=0.3, rel=REL, gap=0.1, repeat=1)
    rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
    x = np.array(left, dtype=float)
    x = x - np.median(x)
    out = {}
    for k, (t_on, t_off) in zip(keys, nominal):
        m = measure(x, rate, t_on, t_off, -200.0, hold=0.3)
        out[k] = m["release"]
    return out


def decide(releases, table, log):
    """音ごとの離した後の傾きと、候補の傾きの比（log2）の差の最大が TOL_LOG2 以内の候補"""
    rel = [r for r in releases if r is not None]
    if not rel:
        log("    no usable release")
        return [], {}
    scores = {}
    for k, m in table.items():
        if m is None:
            scores[k] = math.inf
        elif m == 0.0 or any(r == 0.0 for r in rel):
            # 解放の速さ 0（3dB も下がらない）は、両方が 0 のときだけ合う
            scores[k] = 0.0 if m == 0.0 and all(r == 0.0 for r in rel) else math.inf
        else:
            scores[k] = max(abs(math.log2(r / m)) for r in rel)
    ranked = sorted(scores, key=scores.get)
    ok = [k for k in ranked if scores[k] <= TOL_LOG2]
    log("    best: " + "; ".join(f"RR {k[0]} KSR {k[1]} {scores[k]:.2f}" for k in ranked[:5]))
    log(f"    within tolerance: {ok}")
    return ok, scores


def summarize(ok, table):
    """集合から返す答え。全部の候補の模型の傾きが FAST_SLOPE より急なら「速い」、RR が 1 つなら「決まった」、ほかは集合"""
    if not ok:
        return {"kind": "none"}
    if all(table[k] is not None and table[k] <= FAST_SLOPE for k in ok):
        return {"kind": "fast"}
    rrs = sorted({k[0] for k in ok})
    return {"kind": "decided" if len(rrs) == 1 else "set", "rr": rrs, "ksr": sorted({k[1] for k in ok}), "pairs": ok}


def rr_truth(seed, k):
    """確かめに使う乱数のユーザー音色。キャリアの EGT・RR・KSR、DR 0〜3・SL 0〜6（離す時の大きさを散らす）と、モジュレータの値は乱数"""
    rng = random.Random(f"rrfit-{seed}-{k}")
    v = {name: 0 for name in op.FIELDS}
    v.update({"C.ML": rng.choice([0, 1, 2]), "M.ML": rng.choice([0, 1, 2, 3]), "M.FB": rng.randrange(8), "M.DM": rng.randrange(2),
              "C.DC": rng.randrange(2), "M.TL": rng.randrange(10, 41), "C.KR": rng.randrange(2), "M.KR": rng.randrange(2),
              "C.AR": rng.randint(10, 15), "C.DR": rng.randint(0, 3), "C.SL": rng.randrange(7), "C.EG": rng.randrange(2),
              "C.RR": rng.randrange(16), "M.AR": rng.randint(8, 15), "M.DR": rng.randint(0, 6), "M.SL": rng.randrange(16),
              "M.EG": 1, "M.RR": rng.randrange(16)})
    return v


def fit(x, rate, nominal, items, engine, log):
    """items は音色ごとの (名前, 正解の (EGT, RR, KSR) か None)"""
    x = x - np.median(x)
    floor = floor_db(x, rate)
    found = mf.hw_notes_at(x, rate, [t for t, _ in nominal])
    shifts = [f[0] - t for f, (t, _) in zip(found, nominal) if f is not None]
    shift = float(np.median(shifts)) if shifts else 0.0
    log(f"recording shift {shift:.3f} s (median of {len(shifts)} found onsets); floor {floor:.1f} dB")
    table = cand_table(engine)
    for ksr in (0, 1):
        log(f"model release slopes (dB/s), KSR {ksr}: " + " ".join(f"{rr}:-" if table[(rr, ksr)] is None else f"{rr}:{table[(rr, ksr)]:.0f}"
                                                              for rr in range(16)))
    out = []
    for j, (name, truth) in enumerate(items):
        ms = [measure(x, rate, t_on + shift, t_off + shift, floor) for t_on, t_off in nominal[j * REPEAT:(j + 1) * REPEAT]]
        log(f"{name}" + (f"; truth (EGT, RR, KSR) = {truth}" if truth else ""))
        for m in ms:
            fmt = lambda v, f: "None" if v is None else format(v, f)  # noqa: E731
            log(f"    sustain {fmt(m['sustain'], '.1f')} dB/s; release {fmt(m['release'], '.1f')} dB/s from {fmt(m['start_db'], '.1f')} dB"
                f" over {m['span'] * 1000:.0f} ms")
        ok, scores = decide([m["release"] for m in ms], table, log)
        res = summarize(ok, table)
        log(f"    result: {res}")
        if truth:
            egt, rr, ksr = truth
            expect = (rr, ksr) if egt == 1 else (7, ksr)
            if res["kind"] == "fast":
                verdict = "fast " + ("ok" if table[expect] is not None and table[expect] <= FAST_SLOPE else "WRONG")
            elif res["kind"] == "decided":
                verdict = "RR decided " + ("ok" if res["rr"] == [expect[0]] else "WRONG")
            elif res["kind"] == "set":
                verdict = "set " + ("contains" if expect in ok else "MISSES")
            else:
                verdict = "nothing"
            log(f"    expected (release rate RR, KSR) = {expect}: {verdict}")
        out.append({"name": name, "truth": truth, "measures": ms, "ok": ok, "result": res,
                    "scores": {f"{k[0]},{k[1]}": v for k, v in scores.items()}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="キャリアの解放の速さを、離した後の傾きで当てる")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("truth", "hwtruth"):
        s = sub.add_parser(name)
        s.add_argument("--seed", required=True)
        s.add_argument("--truths", required=True)
        s.add_argument("--engine", required=True)
        s.add_argument("--json")
        if name == "hwtruth":
            s.add_argument("--port", required=True)
            s.add_argument("--device", required=True)
            s.add_argument("--out", required=True)
    rm = sub.add_parser("rom")
    rm.add_argument("--engine", required=True)
    rm.add_argument("--port", required=True)
    rm.add_argument("--device", required=True)
    rm.add_argument("--out", required=True)
    rm.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    rm.add_argument("--json")
    args = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    if args.cmd in ("truth", "hwtruth"):
        ks = [int(v) for v in args.truths.split(",")]
        truths = [rr_truth(args.seed, k) for k in ks]
        song, nominal = rr_song(truths)
        if args.cmd == "hwtruth":
            wav = Path(args.out)
            mf.record_if_needed(song, wav, args.port, args.device)
            rate, x = hwcheck.read_wav(str(wav))
            x = np.asarray(x, dtype=float)
        else:
            rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
            x = np.array(left, dtype=float)
        items = [(f"truth {k} (C.DR {v['C.DR']} C.SL {v['C.SL']} M.TL {v['M.TL']})", (v["C.EG"], v["C.RR"], v["C.KR"]))
                 for k, v in zip(ks, truths)]
    else:
        ks = [int(v) for v in args.patches.split(",")]
        song, nominal = rr_song(ks)
        wav = Path(args.out)
        mf.record_if_needed(song, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
        x = np.asarray(x, dtype=float)
        items = [(f"patch {k}", None) for k in ks]
    out = fit(x, rate, nominal, items, args.engine, log)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
