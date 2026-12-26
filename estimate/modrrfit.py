"""内蔵音色のモジュレータの持続の段の速さ（EGT と RR）を、探り音色への切り替えで読んだ減衰 L(t) の、SL に着いた後の傾きで当てる。

    py estimate/modrrfit.py truth --seed S --truths 1,...,12 --engine DLL [--json OUT]                                # 模型
    py estimate/modrrfit.py truth --seed S --truths 1,...,12 --engine DLL --port COMn --device N --out REC.wav [--json OUT]   # 実チップ
    py estimate/modrrfit.py rom --rom-json A.json,B.json --engine DLL --port COMn --device N --out REC.wav [--patches ...] [--json OUT]
    py estimate/modrrfit.py analyze --json-in OUT.json --engine DLL                                                 # 保存した L(t) を判定し直す

モジュレータは、SL に着いた後の持続の段で、EGT 0 なら RR で下がり、EGT 1 なら止まる。キーオンのままモジュレータの RR が効くのはここだけ。
modfit の romeg と同じ切り替え（探り音色のモジュレータは AR 0・DR 0 で、切り替えた時点の減衰で止まる）を、LONG_TS の時刻
（4 秒まで）で、ブロック 2・4・6 で鳴らし、時刻ごとの減衰 L（TL の段）を読む。ブロックごとに L(t) を折れ線（減衰の段の直線と、持続の段の
直線）に当て、持続の段の傾きを、modfit の速さの表（キャリアだけの音の DR の傾き。持続の段の RR も同じ速さの式）と比べる。折れ目の前の
傾きからは減衰の段の (DR, KSR) も読む。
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
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

LONG_TS = mf.EG_TS + [2.0, 2.5, 3.0, 3.5, 4.0]
SEEN_MAX = 56       # これより大きい L は使わない。側帯が床に近く、L の集合が上限 63 まで広がる
WIDE = 3            # L の集合の幅（最大 − 最小）がこれより広い点は使わない
OUTLIER = 2.5       # 両隣からこれだけ（段）外れた点と、当てはめからこれだけ外れた点（最も外れた点から 2 点まで）を捨てる
KNEE_GAIN = 4.0     # 折れ線にして、差の 2 乗の和（段²）がこれだけ減れば折れ目があるとする
# 折れ目の後に要る点の数。2 点だと、SL に着く途中の 1 点と着いた 1 点を結んだ傾きを持続の段と読む（模型の正解で、DR 2・SL 8・EGT 1 の
# 音の 3.0 秒と 4.0 秒を結んで「RR 1 で下がる」と読みかけた）
KNEE_AFTER = 3
# 折れ目の後の点が、当てた直線からこれだけ（段）より離れていれば、そのブロックは決めない。折れ目のあたりに点が無いと、折れ目を手前の点に
# 置いて、SL に着く前の点と後の点を結んだ傾きを読む（内蔵音色 10 のブロック 2 は 0.2 秒の次が 1.2 秒で、持続の段の傾きを 3.5 倍に読んだ）
SEG_RESID = 1.5
MIN_RISE = 3.0      # 持続の区間で、RR 1・KSR 0 の傾きならこれだけ（段）上がるはずのときだけ「止まる」と言う
FALL_RISE = 5.0     # 持続の区間でこれだけ（段）上がったときだけ傾きを読む。L は ±0.5 段で刻まれ、短い区間の傾きは比で 2 割より狂う
START_LEVEL = 3.0   # 折れ目の無い直線が、キーオンの時刻でこれだけ（段）より上にあれば、初めから持続の段にいたとする
TOL = 0.25          # 傾きの比（log2）の許す差。速さの 1 段は log2 で 0.19〜0.32
TABLE = ROOT / "out" / "hw" / "modfit" / "eg_rate_table.json"


def rr_truth(seed, k):
    """確かめに使う乱数のユーザー音色。モジュレータは SL に 1 秒ほどで着く速さ（DR 2〜12）で、EGT と RR も乱数。RR は持続の段の後も
    L が見える遅いものを多めにする。キャリアは平ら（探り音色の音が大きいまま残る）"""
    rng = random.Random(f"modrr-{seed}-{k}")
    return dict(mf.HOLD_BASE, **{"C.ML": rng.choice(mf.MULTS), "M.ML": rng.choice(mf.MULTS), "M.FB": rng.randrange(8),
                                 "M.DM": rng.randrange(2), "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 25),
                                 "M.AR": rng.randrange(10, 16), "M.DR": rng.randrange(2, 13), "M.SL": rng.randrange(0, 11),
                                 "M.KR": rng.randrange(2), "M.EG": rng.randrange(2),
                                 "M.RR": rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 8, 11])})


def measure(x, rate, notes, after, block, ts_list):
    """modfit.eg_measure と同じに時刻ごとの L の集合を出し、モジュレータを TL 63 にした探り音色との差が最良から TIE の内なら「見えない」
    の印を付ける。{時刻: (L の集合, 誤差, 見えない)}。
    この印では捕まらない誤りがある: 実チップの正解（MULT (10, 10)、EGT 0・RR 6）のブロック 6 で、モジュレータは底に着いているはずの
    0.15〜4 秒の L が全部 33 に絞れ、TL 63 より 0.5 より良く合って、平らに並んで「止まる」と読んだ"""
    out = {}
    unseen_vec = next(g for cb, g in after.items() if cb[5] == 63)
    for ts, note in zip(ts_list, notes):
        if note is None or note[0] + ts + 0.05 + mf.SPAN > note[1] - 0.005:
            out[ts] = ([], None, None)
            continue
        va = mf.line_vector(x, rate, note[0] + ts + 0.05, mf.unit_of(block))
        sa = sorted(((mf.distance(va, g), cb) for cb, g in after.items()), key=lambda s: s[0])
        la = sorted({cb[5] for e, cb in sa if e <= sa[0][0] + mf.TIE}) if sa[0][0] <= mf.FIT_MAX else []
        out[ts] = (la, round(sa[0][0], 2), bool(mf.distance(va, unseen_vec) <= sa[0][0] + mf.TIE))
    return out


def points(curve):
    """{時刻: (L の集合, 誤差[, 見えない])} から (時刻, L) の並び。集合の平均を L とする。見えない点と、アタックの途中の点（modfit.decay_shape
    と同じ）は捨てる"""
    pts = [(t, float(np.mean(o[0]))) for t, o in sorted(curve.items())
           if o[0] and max(o[0]) - min(o[0]) <= WIDE and max(o[0]) <= SEEN_MAX and not (len(o) > 2 and o[2])]
    if len(pts) < 3:
        return pts
    head = [v for _, v in pts[:len(pts) // 2 + 1]]
    i_min = max(i for i, v in enumerate(head) if v == min(head))
    pts = pts[i_min:]
    # アタックの後の L は減らないので、両隣より OUTLIER 段を越えて上か下にある点は外れとして捨てる。折れ線の当てはめは、外れた 1 点を
    # 折れ目で説明してしまう（内蔵音色 7 のブロック 6 の 0.9 秒の 9。前後は 4）
    keep = [p for i, p in enumerate(pts)
            if not (0 < i < len(pts) - 1 and (p[1] > max(pts[i - 1][1], pts[i + 1][1]) + OUTLIER
                                              or p[1] < min(pts[i - 1][1], pts[i + 1][1]) - OUTLIER))]
    return keep


def _lsq(A, y):
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    r = y - A @ coef
    return coef, float(r @ r), r


def fit(pts):
    """直線と折れ線（tk までの傾き a、tk からの傾き b）を当て、折れ線の 2 乗の和が KNEE_GAIN より減れば折れ線を取る。
    外れた点を捨てて当て直す。返すのは {"knee": tk か None, "a", "b", "level_at_knee", "pts", "dropped"}"""
    pts = list(pts)
    dropped = []
    while True:
        t = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        cl, sl, rl = _lsq(np.c_[np.ones_like(t), t], y)
        best = None
        for i in range(1, len(t) - KNEE_AFTER):
            for tk in np.linspace(t[i], t[i + 1], 9):
                A = np.c_[np.ones_like(t), np.minimum(t, tk), np.maximum(t - tk, 0)]
                c, s, r = _lsq(A, y)
                if best is None or s < best[1]:
                    best = (tk, s, c, r)
        if best is not None and sl - best[1] >= KNEE_GAIN:
            tk, _, c, r = best
            res = {"knee": float(tk), "a": float(c[1]), "b": float(c[2]), "level_at_knee": float(c[0] + c[1] * tk)}
        else:
            r = rl
            # キーオンの時刻（0 秒）での高さ。最初の点の高さで見ると、早い時刻の点が欠けた音（内蔵音色 3 のブロック 4 は 0.1 秒が最初で L 3）を、
            # 減衰の段の途中なのに初めから持続の段と読む
            res = {"knee": None, "a": float(cl[1]), "b": float(cl[1]), "level_at_knee": None, "start_level": float(cl[0])}
        worst = int(np.argmax(np.abs(r)))
        if abs(r[worst]) > OUTLIER and len(pts) > 5 and len(dropped) < 2:
            dropped.append(pts.pop(worst))
            continue
        res["pts"] = pts
        res["dropped"] = dropped
        return res


def classify(curve, block, table):
    """1 つのブロックの L(t) から、持続の段が「止まる」か「下がる」か（下がるなら合う (RR, KSR) の候補）を出す"""
    pts = points(curve)
    if len(pts) < 4:
        return {"cls": None, "why": f"{len(pts)} points"}
    f = fit(pts)
    rr1 = -table[(1, 0, block)] / 0.75          # RR 1・KSR 0 の傾き（段/秒）。持続の段で下がるなら、これより遅くはならない
    if f["knee"] is not None:
        seg = [p for p in f["pts"] if p[0] >= f["knee"]]
    elif abs(f["b"]) < 0.5 * rr1 or f["start_level"] >= START_LEVEL:
        # 折れ目が無く、平ら（下がらないか、初めから持続の段）か、初めから高い所にいて傾いている（初めから持続の段）
        seg = f["pts"]
    else:
        return dict(f, cls=None, why="one slope from L = 0; the knee at SL is not seen")
    span = seg[-1][0] - seg[0][0]
    out = dict(f, span=span, rr1_rise=rr1 * span)
    kn = f["knee"] if f["knee"] is not None else seg[0][0]
    base = f["level_at_knee"] if f["knee"] is not None else f["start_level"] + f["a"] * kn
    resid = max(abs(v - (base + f["b"] * (t - kn))) for t, v in seg)
    out["seg_resid"] = resid
    if resid > SEG_RESID:
        return dict(out, cls=None, why=f"not straight after the knee (a point {resid:.1f} off the line)")
    if f["b"] < -0.5 * rr1:
        return dict(out, cls=None, why="L falls back after the knee")
    if f["b"] < 0.5 * rr1:
        if rr1 * span < MIN_RISE:
            return dict(out, cls=None, why="flat, but too short to tell RR 0 from RR 1")
        return dict(out, cls="stop")
    if len(seg) < KNEE_AFTER or f["b"] * span < FALL_RISE:
        return dict(out, cls=None, why="falls, but over too short a span to read the slope")
    cands = []
    for rr in range(1, 16):
        for kr in (0, 1):
            ref = table.get((rr, kr, block))
            if ref is not None and abs(np.log2(0.75 * f["b"] / -ref)) <= TOL:
                cands.append((rr, kr))
    return dict(out, cls="fall", cands=cands)


def decay_rate(per, table):
    """折れ目の前の傾き（減衰の段）から (DR, KSR) の候補。折れ目の前に 2 点以上あり、FALL_RISE 段以上上がるブロックが 2 つ以上あるときだけ、
    ブロックごとの比（log2）の最大が TOL の内のものを返す"""
    slopes = {}
    for b, c in per.items():
        if c.get("knee") is None:
            continue
        pre = [p for p in c["pts"] if p[0] <= c["knee"]]
        if len(pre) >= 2 and c["level_at_knee"] - pre[0][1] >= FALL_RISE:
            slopes[b] = c["a"]
    if len(slopes) < 2:
        return []
    cands = []
    for dr in range(1, 16):
        for kr in (0, 1):
            w = [abs(np.log2(0.75 * s / -table[(dr, kr, b)])) if table.get((dr, kr, b)) else np.inf for b, s in slopes.items()]
            if max(w) <= TOL:
                cands.append((dr, kr))
    return cands


def decide(curves, table):
    """ブロックごとの判定をまとめる。「止まる」が 2 ブロック以上で「下がる」が無ければ止まる。「下がる」が 2 ブロック以上で「止まる」が
    無ければ、ブロックごとの傾きの比（log2）の最大が TOL の内の (RR, KSR) を候補にする。返すのは (ブロックごとの判定, 判定, (RR, KSR) の候補,
    折れ目の前の (DR, KSR) の候補)"""
    per = {b: classify(curves[b], b, table) for b in sorted(curves)}
    decay = decay_rate(per, table)
    stops = [b for b, c in per.items() if c["cls"] == "stop"]
    falls = [b for b, c in per.items() if c["cls"] == "fall"]
    if stops and falls:
        return per, None, [], decay
    if stops:
        return per, ("stop" if len(stops) >= 2 else None), [], decay
    # 1 ブロックだけの「下がる」では決めない。実チップの正解（DR 4・SL 8・EGT 0・RR 8）のブロック 4 で、SL に着く前の 2 点と後の 1 点を
    # 折れ目の後の 3 点と取り、RR を 3 と読んだ（折れ目のあたりの 0.3〜0.9 秒に点が無かった）
    if len(falls) < 2:
        return per, None, [], decay
    cands = []
    for rr in range(1, 16):
        for kr in (0, 1):
            worst = 0.0
            for b in falls:
                ref = table.get((rr, kr, b))
                if ref is None:
                    worst = np.inf
                    break
                worst = max(worst, abs(np.log2(0.75 * per[b]["b"] / -ref)))
            if worst <= TOL:
                cands.append((rr, kr))
    return per, ("fall" if cands else None), cands, decay


def show(per, verdict, cands, decay, log):
    for b, c in per.items():
        if c.get("cls") is None and "pts" not in c:
            log(f"    block {b}: {c['why']}")
            continue
        knee = f"knee {c['knee']:.3f} s at L {c['level_at_knee']:.1f}, " if c.get("knee") is not None else "no knee, "
        drop = f", dropped {[(round(t, 3), v) for t, v in c['dropped']]}" if c.get("dropped") else ""
        tail = (f"-> {c['cls']}" + (f" {c['cands']}" if c.get("cls") == "fall" else "") if c.get("cls") else f"-> undecided ({c['why']})")
        log(f"    block {b}: {knee}slopes {c['a']:.2f} / {c['b']:.2f} TL/s"
            + (f", sustain span {c['span']:.2f} s (RR 1 would rise {c['rr1_rise']:.1f})" if "span" in c else "") + f"{drop} {tail}")
    log(f"    verdict: {verdict}" + (f" (RR, KSR) {cands}" if verdict == "fall" else "") + f"; decay before the knee (DR, KSR) {decay}")


def truth_check(v, verdict, cands):
    """正解との突き合わせ。持続の段で止まる正解は、EGT 1、RR 0、または DR 0 で SL に着かないもの（音で区別できない組）"""
    stop = v["M.EG"] == 1 or v["M.RR"] == 0 or (v["M.DR"] == 0 and v["M.SL"] != 0)
    if verdict is None:
        return "undecided"
    if verdict == "stop":
        return "hit" if stop else "MISS"
    if stop:
        return "MISS"
    return "hit" if (v["M.RR"], v["M.KR"]) in [tuple(c) for c in cands] else "MISS (outside)"


def decay_check(v, decay):
    if not decay:
        return "decay undecided"
    return "decay hit" if (v["M.DR"], v["M.KR"]) in [tuple(c) for c in decay] else "decay MISS"


def main(argv=None):
    ap = argparse.ArgumentParser(description="モジュレータの持続の段の速さ（EGT・RR）を、SL に着いた後の L(t) の傾きで当てる")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("truth", help="乱数の正解で確かめる（--out があれば実チップで録る。無ければ模型で描く）")
    tr.add_argument("--seed", required=True)
    tr.add_argument("--truths", required=True)
    tr.add_argument("--engine", required=True)
    tr.add_argument("--port")
    tr.add_argument("--device")
    tr.add_argument("--out")
    tr.add_argument("--json")
    rm = sub.add_parser("rom", help="内蔵音色を実チップで録って当てる")
    rm.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    rm.add_argument("--rom-json", required=True, help="modfit rom の JSON（カンマで区切って複数）。組・FB・DM・DC をここから取る")
    rm.add_argument("--engine", required=True)
    rm.add_argument("--port", required=True)
    rm.add_argument("--device", required=True)
    rm.add_argument("--out", required=True)
    rm.add_argument("--json")
    an = sub.add_parser("analyze", help="保存した L(t) を判定し直す")
    an.add_argument("--json-in", required=True)
    an.add_argument("--engine", required=True)
    args = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    table = mf.rate_table(args.engine, TABLE)
    if args.cmd == "analyze":
        tally = {}
        for e in json.loads(Path(args.json_in).read_text(encoding="utf-8")):
            curves = {int(b): {float(t): o for t, o in c.items()} for b, c in e["curves"].items()}
            log(f"{'truth' if e.get('truth') else 'patch'} {e['key']}" + (f": {e['truth_text']}" if e.get("truth_text") else ""))
            per, verdict, cands, decay = decide(curves, table)
            show(per, verdict, cands, decay, log)
            if e.get("truth"):
                for r in (truth_check(e["truth"], verdict, cands), decay_check(e["truth"], decay)):
                    tally[r] = tally.get(r, 0) + 1
                    log(f"    truth: {r}")
        if tally:
            log(f"tally {tally}")
        return 0

    if args.cmd == "truth":
        ks = [int(v) for v in args.truths.split(",")]
        voices = [rr_truth(args.seed, k) for k in ks]
        probes = [mf.eg_probe((v["C.ML"], v["M.ML"]), v["M.FB"], v["M.DM"], v["C.DC"]) for v in voices]
    else:
        ks, voices, probes = [], [], []
        for k in [int(v) for v in args.patches.split(",")]:
            d = mf.decided_sets(args.rom_json.split(","), k)
            if d is None or d[0] is None:
                log(f"patch {k}: the MULT pair is not decided; skipped")
                continue
            pair, fbs, dms, dcs = d
            ks.append(k)
            voices.append(k)
            probes.append(mf.eg_probe(pair, fbs[0], dms[0], dcs[0]))
    song, nominal = mf.eg_song(voices, probes, ts_list=LONG_TS)
    if args.out:
        wav = Path(args.out)
        mf.record_if_needed(song, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
    else:
        rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
        x = np.array(left, dtype=float)
    x = x - np.median(x)
    notes = mf.hw_notes_at(x, rate, nominal)
    n_ts = len(LONG_TS)
    out, tally = [], {}
    for i, (k, v, probe) in enumerate(zip(ks, voices, probes)):
        if isinstance(v, dict):
            text = (f"MULT {(v['C.ML'], v['M.ML'])} FB {v['M.FB']} TL {v['M.TL']}; AR {v['M.AR']} DR {v['M.DR']} SL {v['M.SL']} "
                    f"KSR {v['M.KR']} EGT {v['M.EG']} RR {v['M.RR']}")
            log(f"truth {k}: {text}")
        else:
            text = None
            log(f"patch {k}: probe MULT {(probe['C.ML'], probe['M.ML'])} FB {probe['M.FB']} DM {probe['M.DM']} DC {probe['C.DC']}")
        curves = {}
        for j, b in enumerate(mf.EG_BLOCKS):
            i0 = (i * len(mf.EG_BLOCKS) + j) * n_ts
            curves[b] = measure(x, rate, notes[i0:i0 + n_ts], mf.eg_after(args.engine, probe, b), b, LONG_TS)

            def txt(o):
                s = o[0] if len(o[0]) <= 3 else f"{o[0][0]}..{o[0][-1]}"
                return f"{s}{'(unseen)' if o[2] else ''}"
            log(f"    block {b}: L(t) " + " ".join(f"{ts}:{txt(curves[b][ts])}" for ts in LONG_TS))
        per, verdict, cands, decay = decide(curves, table)
        show(per, verdict, cands, decay, log)
        e = {"key": k, "curves": {str(b): {str(t): o for t, o in c.items()} for b, c in curves.items()}, "verdict": verdict, "cands": cands,
             "decay": decay}
        if isinstance(v, dict):
            for r in (truth_check(v, verdict, cands), decay_check(v, decay)):
                tally[r] = tally.get(r, 0) + 1
                log(f"    truth: {r}")
            e.update(truth={n: v[n] for n in ("M.AR", "M.DR", "M.SL", "M.KR", "M.EG", "M.RR")}, truth_text=text)
        out.append(e)
    if tally:
        log(f"tally {tally}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
