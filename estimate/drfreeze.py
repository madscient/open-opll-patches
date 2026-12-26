"""内蔵音色のキャリアの減衰の曲線を、止める探り音色の大きさで時刻ごとに読み、DR・KSR・SL と持続の段の傾きを当てる。

    py estimate/drfreeze.py truth --seed S --truths 1,...,12 --engine DLL [--json OUT]                                   # 模型
    py estimate/drfreeze.py truth --seed S --truths 1,...,12 --engine DLL --port COMn --device N --out REC.wav [--json OUT]   # 実チップ
    py estimate/drfreeze.py rom --engine DLL --port COMn --device N --out REC.wav [--patches 1,...,15] [--json OUT]
    py estimate/drfreeze.py again --json-in OUT.json --engine DLL                                                         # 判定し直す

slfreeze.py の止める探り音色を、替える時刻を CURVE_TS に並べて、ブロック 2・4・6 で鳴らす。時刻ごとの差（探り音色を新しく鳴らした音と
比べたキャリアの減衰 A、dB）を、modrrfit と同じ折れ線（減衰の段の直線と持続の段の直線）に当てる。折れ目の前の傾きを速さの表（キャリアだけの
音の DR の傾き。modfit.rate_table）と比べて (DR, KSR) を、折れ目の高さから SL を、折れ目の後の傾きから持続の段の速さを読む。
"""
import argparse
import json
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
import modrrfit as mr  # noqa: E402
import opllpatch as op  # noqa: E402
import slfreeze as sf  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

R = vgm.VGM_RATE
CURVE_TS = [0.03, 0.04, 0.05, 0.065, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5]
BLOCKS = [2, 4, 6]
AFTER = 0.35        # 替えてから離すまで。大きさは slfreeze.rms_db で離す 0.30〜0.05 秒前を測るので、替えた時刻から 0.05 秒あける
REF_HOLD = 0.5
GAP = 0.3
STEP_DB = 0.75      # modrrfit の折れ線の当てはめは TL の段（0.75dB）で数える
MAX_DB = 25.5       # これより深い点は使わない（深いほど差が大きく出る）
PRE_RISE_DB = 2.0   # 折れ目の前がこれだけ（dB）以上上がるブロックだけで DR を読む
TOL = 0.25          # 傾きの比（log2）の許す差
FLAT_DB_S = 0.5     # 折れ目の後の傾きがこれ（dB/秒）より小さければ、持続の段で止まる
START_DB = 2.0      # 折れ目の無い線が 0 秒でこれ（dB）より上から始まれば、最初の点の前に SL に着いていたとする
LEVEL_WIN = (0.15, 0.02)   # 大きさは予定の離す時刻の 0.15〜0.02 秒前（替える書き込みが 0.18 秒まで遅れても、替えた後に入る）
SW_SEARCH = (0.03, 0.25)   # 替えた時刻を、予定の替える時刻の 0.03 秒前から 0.25 秒後まで探す
SW_MIN_PRE, SW_CONTRAST, ONSET_DB = 0.03, 3.0, 15.0   # 切り替えの前の長さの下限（秒）、切り替えの跳びの大きさ（dB）、音の頭とする立ち上がり（dB）


def cr_truth(seed, k):
    """確かめに使う乱数のユーザー音色。キャリアは AR 10〜15、DR 1〜9、SL 1〜8、KSR、EGT（RR 0〜4）が乱数。モジュレータは平らで値は乱数"""
    rng = random.Random(f"drfreeze-{seed}-{k}")
    return dict(mf.HOLD_BASE, **{"C.ML": rng.choice(mf.MULTS), "M.ML": rng.choice(mf.MULTS), "M.FB": rng.randrange(8),
                                 "M.DM": rng.randrange(2), "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 41),
                                 "C.AR": rng.randrange(10, 16), "C.DR": rng.randrange(1, 10), "C.SL": rng.randrange(1, 9),
                                 "C.KR": rng.randrange(2), "C.KSL": rng.randrange(4), "C.EG": rng.randrange(2), "C.RR": rng.randrange(0, 5)})


def song(voices):
    """音色ごと・ブロックごとに、CURVE_TS の各時刻で止める探り音色に替える音と、探り音色だけの音を鳴らす。(曲, [(音色, ブロック, TS か None, 予定の頭)])"""
    probe = op.encode(sf.PROBE)
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF)]
    t = mf.HW_LEAD
    plan = []
    for i, v in enumerate(voices):
        for b in BLOCKS:
            key = (b << 1) | (mf.FNUM >> 8)
            for ts in CURVE_TS + [None]:
                pre = round((t - 0.1) * R)
                if ts is None:
                    ev += [(pre, j, val) for j, val in enumerate(probe)] + [(pre, 0x30, 0x00)]
                    hold = REF_HOLD
                elif isinstance(v, dict):
                    ev += [(pre, j, val) for j, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
                    ev += [(round((t + ts) * R), j, val) for j, val in enumerate(probe)]
                    hold = ts + AFTER
                else:
                    ev += [(pre, j, val) for j, val in enumerate(probe)] + [(pre, 0x30, v << 4), (round((t + ts) * R), 0x30, 0x00)]
                    hold = ts + AFTER
                ev += [(pre, 0x20, key), (round(t * R), 0x20, 0x10 | key), (round((t + hold) * R), 0x20, key)]
                plan.append((i, b, ts, t))
                t += hold + GAP
    ev.append((round(t * R), 0x0F, 0x00))
    return mf.write_events(ev, t), plan


def level_db(x, rate, t_off):
    """予定の離す時刻 t_off の LEVEL_WIN[0] 秒前から LEVEL_WIN[1] 秒前までの大きさ（dB）"""
    a, b = int((t_off - LEVEL_WIN[0]) * rate), int((t_off - LEVEL_WIN[1]) * rate)
    seg = x[a:b]
    return float(10 * np.log10(np.mean((seg - seg.mean()) ** 2) + 1e-24))


def resid(x, rate, t, hz):
    """t を中心にした基本波の 2 周期の窓で正弦波を当てはめ、外れた分の割合"""
    n = int(round(2 * rate / hz))
    c = int(round(t * rate))
    seg = x[c - n // 2:c + n // 2]
    tt = np.arange(len(seg)) / rate
    basis = np.stack([np.cos(2 * np.pi * hz * tt), np.sin(2 * np.pi * hz * tt), np.ones_like(tt)], axis=1)
    coef = np.linalg.lstsq(basis, seg, rcond=None)[0]
    total = float(np.sum((seg - seg.mean()) ** 2))
    return float(np.sum((seg - basis @ coef) ** 2)) / total if total > 0 else np.nan


def onset(level, dt, t_sched, floor):
    """予定の頭 t_sched の 0.02 秒前から 0.4 秒の内で、dt 秒ごとの大きさ level が雑音の床より ONSET_DB 上を越えた最初の時刻。無ければ None"""
    a, b = int((t_sched - 0.02) / dt), int((t_sched + 0.4) / dt)
    above = np.nonzero(level[a:b] > floor + ONSET_DB)[0]
    return (a + above[0]) * dt if len(above) else None


def switch_at(x, rate, t_sched, t_off, hz):
    """替えた時刻。予定の替える時刻の SW_SEARCH の範囲で、正弦波から外れた分の割合が、替える前（予定の 0.03〜0.01 秒前）の中央値と
    替えた後（離す 0.1〜0.03 秒前）の中央値の幾何平均を下回り、そのまま 10ms 続いた最初の時刻。替える前の音がもともと正弦波に近ければ None"""
    pre = np.nanmedian([resid(x, rate, t, hz) for t in np.arange(t_sched - 0.03, t_sched - 0.01, 0.001)])
    post = np.nanmedian([resid(x, rate, t, hz) for t in np.arange(t_off - 0.1, t_off - 0.03, 0.002)])
    if not pre >= SW_MIN_PRE or not post <= pre / SW_CONTRAST:
        return None
    thr = np.sqrt(pre * max(post, 1e-6))
    grid = np.arange(t_sched - SW_SEARCH[0], min(t_sched + SW_SEARCH[1], t_off - 0.05), 0.0005)
    below = np.array([resid(x, rate, t, hz) < thr for t in grid])
    run = int(round(0.01 / 0.0005))
    for k in range(len(grid) - run):
        if below[k:k + run].all():
            return float(grid[k])
    return None


def measure(x, rate, plan, shift):
    """{(音色, ブロック): {音の頭から替えた時刻までの秒: 減衰 dB}} と、替えた時刻を見つけた音の数。替える書き込みは遅れることがあり
    （実チップの正解で、0.25 秒の音がほぼ 0.35 秒の減衰で止まった）、予定の時刻で並べると曲線が乱れる。音の頭と替えた時刻を波形から
    見つけ、見つからなければ予定の時刻を使う"""
    w = max(1, int(0.001 * rate))
    k = len(x) // w
    lv = 20 * np.log10(np.sqrt(np.mean(x[:k * w].reshape(k, w) ** 2, axis=1)) + 1e-12)
    floor = float(np.percentile(lv, 10))
    out, refs, found = {}, {}, 0
    for i, b, ts, t in plan:
        if ts is None:
            refs[(i, b)] = level_db(x, rate, t + REF_HOLD + shift)
    for i, b, ts, t in plan:
        if ts is None:
            continue
        t_s, t_off = t + shift, t + ts + AFTER + shift
        head = onset(lv, w / rate, t_s, floor)
        sw = switch_at(x, rate, t_s + ts, t_off, 440.0 * 2 ** (b - mf.BLOCK))
        found += sw is not None
        t_el = (sw if sw is not None else t_s + ts) - (head if head is not None else t_s)
        out.setdefault((i, b), {})[round(t_el, 4)] = round(refs[(i, b)] - level_db(x, rate, t_off), 3)
    return out, found


def block_fit(curve):
    """1 つのブロックの {TS: 減衰 dB} を折れ線に当てる。アタックの途中の点（減衰が最小になる前）と、MAX_DB より深い点は捨てる"""
    pts = [(t, a) for t, a in sorted(curve.items()) if a <= MAX_DB]
    if len(pts) < 4:
        return None
    head = [a for _, a in pts[:len(pts) // 2 + 1]]
    i_min = max(i for i, a in enumerate(head) if a == min(head))
    pts = pts[i_min:]
    if len(pts) < 4:
        return None
    f = mr.fit([(t, a / STEP_DB) for t, a in pts])
    res = {"pts": pts, "knee": f["knee"], "a": f["a"] * STEP_DB, "b": f["b"] * STEP_DB,
           "level_at_knee": None if f["level_at_knee"] is None else f["level_at_knee"] * STEP_DB,
           "start": None if f["knee"] is not None else f["start_level"] * STEP_DB}
    pre = [p for p in pts if f["knee"] is not None and p[0] <= f["knee"]]
    res["pre_rise"] = (res["level_at_knee"] - pre[0][1]) if len(pre) >= 2 else 0.0
    return res


def rate_cands(slopes, table):
    """{ブロック: 傾き dB/秒} の 2 ブロック以上から、比の log2 の最大が TOL の内の (速さ, KSR)"""
    if len(slopes) < 2:
        return []
    out = []
    for r in range(1, 16):
        for kr in (0, 1):
            w = [abs(np.log2(s / -table[(r, kr, b)])) if table.get((r, kr, b)) and s > 0 else np.inf for b, s in slopes.items()]
            if max(w) <= TOL:
                out.append((r, kr))
    return out


def decide(curves, table, log):
    """{ブロック: {TS: dB}} から (DR, KSR) の候補、SL、持続の段（止まる / (RR, KSR) の候補）"""
    fits = {}
    for b, c in curves.items():
        f = block_fit(c)
        fits[b] = f
        if f is None:
            log(f"    block {b}: too few points")
            continue
        kn = f"knee {f['knee']:.3f} s at {f['level_at_knee']:.2f} dB" if f["knee"] is not None else f"no knee (starts at {f['start']:.2f} dB)"
        log(f"    block {b}: {kn}; slopes {f['a']:.2f} / {f['b']:.2f} dB/s; points " + " ".join(f"{t}:{a:.2f}" for t, a in f["pts"]))
    good = {b: f for b, f in fits.items() if f is not None}
    dr = rate_cands({b: f["a"] for b, f in good.items() if f["knee"] is not None and f["pre_rise"] >= PRE_RISE_DB}, table)
    # SL に着く高さと持続の段の傾き。折れ目があればその高さと後の傾き。折れ目が無くても、最初の点の前に SL に着いていれば（速い DR）、
    # 平らな線か、0 秒で START_DB より上から始まる線になり、その高さと傾きを使う。0 から 1 本の傾きで上がる線は、減衰の段の途中か、SL 0 から
    # 持続の段で下がっているのかが分からないので使わない
    levels, post = [], {}
    for b, f in good.items():
        if f["knee"] is not None:
            levels.append(f["level_at_knee"])
            post[b] = f["b"]
        elif abs(f["a"]) < FLAT_DB_S:
            levels.append(float(np.mean([a for _, a in f["pts"]])))
            post[b] = f["a"]
        elif f["start"] >= START_DB:
            levels.append(f["start"])
            post[b] = f["a"]
    sl = None
    if len(levels) >= 2 and max(levels) - min(levels) <= 1.0:
        m = float(np.mean(levels))
        if abs(m - 3 * round(m / 3)) <= sf.STEP_TOL:
            sl = int(round(m / 3))
    if len(post) >= 2 and all(abs(s) < FLAT_DB_S for s in post.values()):
        sustain = "stop"
    elif len(post) >= 2 and all(s >= FLAT_DB_S for s in post.values()):
        sustain = rate_cands(post, table)
    else:
        sustain = None
    log(f"    -> DR {dr}; SL {sl} (knee levels {[round(v, 2) for v in levels]}); sustain {sustain}")
    return {"dr": dr, "sl": sl, "sustain": sustain, "fits": {str(b): f for b, f in fits.items()}}


def check(v, res):
    out = []
    out.append("DR " + ("undecided" if not res["dr"] else ("hit" if (v["C.DR"], v["C.KR"]) in res["dr"] else "MISS")))
    out.append("SL " + ("undecided" if res["sl"] is None else ("hit" if res["sl"] == v["C.SL"] else "MISS")))
    stop = v["C.EG"] == 1 or v["C.RR"] == 0
    s = res["sustain"]
    if s is None or s == []:
        out.append("sustain undecided")
    elif s == "stop":
        out.append("sustain " + ("hit" if stop else "MISS"))
    else:
        out.append("sustain " + ("hit" if not stop and (v["C.RR"], v["C.KR"]) in s else "MISS"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="キャリアの減衰の曲線を止める探り音色で読み、DR・KSR・SL を当てる")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("truth")
    tr.add_argument("--seed", required=True)
    tr.add_argument("--truths", required=True)
    rm = sub.add_parser("rom")
    rm.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    for p in (tr, rm):
        p.add_argument("--engine", required=True)
        p.add_argument("--port")
        p.add_argument("--device")
        p.add_argument("--out")
        p.add_argument("--json")
    ag = sub.add_parser("again")
    ag.add_argument("--json-in", required=True)
    ag.add_argument("--engine", required=True)
    args = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    table = {k: (v * 1.0 if v is not None else None) for k, v in mf.rate_table(args.engine, mr.TABLE).items()}
    tally = {}

    def judge(name, v, curves):
        log(name)
        res = decide(curves, table, log)
        if isinstance(v, dict):
            for r in check(v, res):
                tally[r] = tally.get(r, 0) + 1
                log(f"    truth: {r}")
        return res

    if args.cmd == "again":
        for e in json.loads(Path(args.json_in).read_text(encoding="utf-8")):
            curves = {int(b): {float(t): a for t, a in c.items()} for b, c in e["curves"].items()}
            judge(e["name"], e.get("truth"), curves)
        log(f"tally {tally}")
        return 0
    if args.cmd == "truth":
        ks = [int(v) for v in args.truths.split(",")]
        voices = [cr_truth(args.seed, k) for k in ks]
    else:
        ks = [int(v) for v in args.patches.split(",")]
        voices = ks
    sg, plan = song(voices)
    if args.out:
        wav = Path(args.out)
        mf.record_if_needed(sg, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
    else:
        rate, left, _ = vgm2wav.render(vgm.read(sg.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
        x = np.array(left, dtype=float)
    x = x - np.median(x)
    notes = mf.hw_notes_at(x, rate, [p[3] for p in plan])
    ends = [n[1] - (t + REF_HOLD) for (i, b, ts, t), n in zip(plan, notes) if ts is None and n is not None]
    shift = float(np.median(ends))
    log(f"shift {shift:.3f} s (from {len(ends)} reference notes; spread {min(ends) - shift:+.3f}..{max(ends) - shift:+.3f})")
    curves_all, found = measure(x, rate, plan, shift)
    log(f"switch found in {found} of {sum(p[2] is not None for p in plan)} notes")
    out = []
    for i, (k, v) in enumerate(zip(ks, voices)):
        curves = {b: curves_all[(i, b)] for b in BLOCKS}
        if isinstance(v, dict):
            name = (f"truth {k}: AR {v['C.AR']} DR {v['C.DR']} SL {v['C.SL']} KSR {v['C.KR']} EGT {v['C.EG']} RR {v['C.RR']} "
                    f"(MULT {(v['C.ML'], v['M.ML'])} FB {v['M.FB']})")
        else:
            name = f"patch {k}"
        res = judge(name, v, curves)
        out.append({"key": k, "name": name, "curves": {str(b): {str(t): a for t, a in c.items()} for b, c in curves.items()},
                    "truth": {n: v[n] for n in ("C.AR", "C.DR", "C.SL", "C.KR", "C.EG", "C.RR")} if isinstance(v, dict) else None,
                    "dr": res["dr"], "sl": res["sl"], "sustain": res["sustain"]})
    if tally:
        log(f"tally {tally}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
