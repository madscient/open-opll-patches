"""キャリアが減衰の段にいるか持続の段にいるかを替える探り音色で見分け、「線」の音色の SL を読む。

    py estimate/stageprobe.py truth --seed S --truths 1,...,12 --engine DLL [--port MSXGCA:COMn --device N --out REC.wav] [--json OUT]
    py estimate/stageprobe.py rom --lines K:R:KSR,... --engine DLL --port MSXGCA:COMn --device N --out REC.wav [--json OUT]
    py estimate/stageprobe.py again --json-in OUT.json [--json-in ...]

鳴らしている途中で 2 つの探り音色に替える。止める探り音色（slfreeze.PROBE。DR 0・SL 0・EGT 1）は替えた時点の減衰 F で止まる。見分ける
探り音色（DR 15・SL 15・EGT 1）は、減衰の段にいれば SL 15（45dB）まで一気に下がって止まり、持続の段にいれば EGT 1 で F のまま止まる
（持続の段から減衰の段には戻らない。模型の読み）。見分ける探り音色の減衰 P と F の差が 0 に近ければ持続の段、大きければ減衰の段。
減衰の段は、減衰が SL × 3dB に着いた所で持続の段に移るので、移った前後の 2 点の深さで SL × 3dB を挟む。
替える時刻は、音色の「線」の傾き（速さ r・KSR k。15 段）から、減衰が LEVELS_DB の深さになる時刻に置く。アタックの途中で替えると AR 15 の
探り音色はそこで止まるので、F が下がりきる前の点は使わない。
替えた時刻は予定の時刻を使う（MGA の経路の書き込みの時刻を当てにする。SPFM の台では書き込みが遅れるので使わない）。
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
import drfreeze as dz  # noqa: E402
import hwcheck  # noqa: E402
import modfit as mf  # noqa: E402
import modrrfit as mr  # noqa: E402
import opllpatch as op  # noqa: E402
import slfreeze as sf  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

R = vgm.VGM_RATE
LEVELS_DB = list(range(1, 38, 2))
BLOCKS = mf.EG_BLOCKS
MAX_SLOPE = 100.0    # dB/秒。これを越えない中で最も速いブロックで鳴らす（曲を短くする）
FREEZE = sf.PROBE
STAGE = dict(sf.PROBE, **{"C.DR": 15, "C.SL": 15})
# 段の見分け。減衰の段の P は、見分ける探り音色が SL 15 まで落ちた深さ（録音ごとの DROP。実チップの YM2423 で 42.2dB、模型で 48dB）に
# そろい、書き込みの遅れによらない。持続の段の P は替えた時点の深さで、F との差は 2 つの音の替えた時刻の違い（MGA の経路でも、たまに
# 十数〜百数十 ms 遅れる）に傾きを掛けた分になる
DROP_MIN_GAP = 6.0   # P − F がこれより大きい点の P の中央値を DROP とする
DROP_TOL = 1.5       # P が DROP − これより深ければ減衰の段
DEC_GAP = 3.0        # 減衰の段は、さらに P − F がこれより大きいこと
SUS_TOL = 3.0        # 持続の段は、P が DROP − DROP_TOL より浅く、|P − F| がこれの内
MAX_BAD = 2          # 境目の前後の段と合わない点（外れ値として除く）の数の上限
FIT_MAX_DB = 25.5    # 線の当てはめに使う深さの上限（深いほど大きく出る）
FIT_RESID = 2.0      # 線の当てはめで、これより離れた点を除いて当て直す
SL_TOL = 0.5         # SL × 3dB を挟む深さの許す差
FORMS = ["a", "b", "knee", "c"]


def st_truth(seed, k):
    """確かめに使う乱数のユーザー音色。キャリアは 1 本の線（速さ r 2〜7）の 4 つの形を k で回す。
    a: SL 0・EGT 0・RR = r（DR は乱数）、b: DR = r・SL 1〜12・EGT 0・RR = r、knee: DR = r・SL 1〜12・EGT 1、c: DR = r・SL 13〜15。
    AR 13〜15、KSR・KSL は乱数。モジュレータは平らで値は乱数"""
    rng = random.Random(f"stageprobe-{seed}-{k}")
    form = FORMS[k % len(FORMS)]
    r = rng.randrange(2, 8)
    v = dict(mf.HOLD_BASE, **{"C.ML": rng.choice(mf.MULTS), "M.ML": rng.choice(mf.MULTS), "M.FB": rng.randrange(8),
                              "M.DM": rng.randrange(2), "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 41),
                              "C.AR": rng.randrange(13, 16), "C.KR": rng.randrange(2), "C.KSL": rng.randrange(4)})
    if form == "a":
        v.update({"C.DR": rng.randrange(1, 16), "C.SL": 0, "C.EG": 0, "C.RR": r})
    elif form == "b":
        v.update({"C.DR": r, "C.SL": rng.randrange(1, 13), "C.EG": 0, "C.RR": r})
    elif form == "knee":
        v.update({"C.DR": r, "C.SL": rng.randrange(1, 13), "C.EG": 1, "C.RR": rng.randrange(16)})
    else:
        v.update({"C.DR": r, "C.SL": rng.randrange(13, 16), "C.EG": rng.randrange(2), "C.RR": rng.randrange(16)})
    return v, form, r


def pick_block(table, r, kr):
    """線の速さ r・KSR kr を鳴らすブロックと、その傾き（dB/秒、正）"""
    slopes = {b: -table[(r, kr, b)] for b in BLOCKS if table.get((r, kr, b))}
    ok = {b: s for b, s in slopes.items() if s <= MAX_SLOPE}
    b = max(ok, key=ok.get) if ok else min(slopes, key=slopes.get)
    return b, slopes[b]


def song(items):
    """items [(音色, ブロック, 替える時刻の並び)]。音色ごとに、止める探り音色だけの音（基準）と、時刻ごとに 2 つの探り音色に替える音を
    鳴らす。(曲, [(音色の番号, 探り音色 'ref'・'freeze'・'stage', 替える時刻, 予定の頭)])"""
    probes = {"freeze": op.encode(FREEZE), "stage": op.encode(STAGE)}
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF)]
    t = mf.HW_LEAD
    plan = []
    for i, (v, b, ts_list) in enumerate(items):
        key = (b << 1) | (mf.FNUM >> 8)
        notes = [("ref", None)] + [(kind, ts) for ts in ts_list for kind in ("freeze", "stage")]
        for kind, ts in notes:
            pre = round((t - 0.1) * R)
            if kind == "ref":
                ev += [(pre, j, val) for j, val in enumerate(probes["freeze"])] + [(pre, 0x30, 0x00)]
                hold = dz.REF_HOLD
            elif isinstance(v, dict):
                ev += [(pre, j, val) for j, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
                # ユーザー音色どうしの切り替えは 8 個の書き込みで、1 個ずつ効く。05h（DR 15）を 07h（SL 15）より先に書くと、その間に元の SL まで
                # 一気に下がって持続の段に入り、そこで止まる。07h（RR 15）を 01h（EGT 1）より先に書くと、持続の段の音が元の EGT 0 のまま RR 15 で
                # 消える（どちらも模型の m1 で見た）。01h を先に、05h を最後に書く
                regs = probes[kind]
                ev += [(round((t + ts) * R), j, regs[j]) for j in (0, 1, 2, 3, 4, 6, 7, 5)]
                hold = ts + dz.AFTER
            else:
                ev += [(pre, j, val) for j, val in enumerate(probes[kind])] + [(pre, 0x30, v << 4), (round((t + ts) * R), 0x30, 0x00)]
                hold = ts + dz.AFTER
            ev += [(pre, 0x20, key), (round(t * R), 0x20, 0x10 | key), (round((t + hold) * R), 0x20, key)]
            plan.append((i, kind, ts, t))
            t += hold + dz.GAP
    ev.append((round(t * R), 0x0F, 0x00))
    return mf.write_events(ev, t), plan


def measure(x, rate, plan, shift):
    """{音色の番号: [(替える時刻, F, P)]}（dB。基準の音との差）"""
    refs = {i: dz.level_db(x, rate, t + dz.REF_HOLD + shift) for i, kind, ts, t in plan if kind == "ref"}
    got = {}
    for i, kind, ts, t in plan:
        if kind != "ref":
            got.setdefault(i, {}).setdefault(ts, {})[kind] = round(refs[i] - dz.level_db(x, rate, t + ts + dz.AFTER + shift), 3)
    return {i: [(ts, d["freeze"], d["stage"]) for ts, d in sorted(pts.items())] for i, pts in got.items()}


def drop_level(all_points):
    """録音の全部の点から DROP（減衰の段の P のそろう深さ）。そういう点が無ければ None"""
    ps = [p for pts in all_points for _, f, p in pts if p - f > DROP_MIN_GAP]
    return float(np.median(ps)) if ps else None


def line_fit(pts):
    """[(時刻, F)] の直線。FIT_RESID より離れた点（止める音の書き込みの遅れ）を除いて当て直す。2 点に満たなければ None"""
    if len(pts) < 2:
        return None
    t, f = np.array(pts).T
    c = np.polyfit(t, f, 1)
    keep = np.abs(np.polyval(c, t) - f) <= FIT_RESID
    return np.polyfit(t[keep], f[keep], 1) if keep.sum() >= 2 else c


def decide(points, drop, log):
    """[(時刻, F, P)] と DROP から {'states', 'split', 'bad', 'sl'（候補の並び）, 'sl_min'（全部が減衰の段のときの下限）}"""
    # アタックの途中の点（F が最小になる前）を捨てる。最小が並ぶときは最初の位置で切る（最初の点の前に SL に着いた音は F が全部同じで、
    # 最後の位置で切ると減衰の段の最初の点を捨てる。modstage の模型の m1 で見つけた）
    fs = [f for _, f, _ in points]
    head = fs[:len(fs) // 2 + 1]
    i_min = head.index(min(head))
    pts = points[i_min:]
    states = []
    for t, f, p in pts:
        if drop is not None:
            dec = p >= drop - DROP_TOL and p - f >= DEC_GAP
            sus = p < drop - DROP_TOL and abs(p - f) <= SUS_TOL
        else:
            dec, sus = p - f >= DROP_MIN_GAP, abs(p - f) <= SUS_TOL
        states.append("D" if dec else ("S" if sus else "?"))
    seq = "".join(states)
    log("    points " + " ".join(f"{t:.3f}:{f:.1f}/{p - f:+.1f}{s}" for (t, f, p), s in zip(pts, states)))
    res = {"states": seq, "split": None, "bad": None, "sl": None, "sl_min": None}
    # 境目 j（j より前が減衰の段、j から後が持続の段）ごとに合わない点を数え、最も少ない j を取る
    cost = [sum(s != "D" for s in seq[:j]) + sum(s != "S" for s in seq[j:]) for j in range(len(seq) + 1)]
    best = min(cost)
    js = [j for j, c in enumerate(cost) if c == best]
    if best > MAX_BAD or max(js) - min(js) > 2:
        log(f"    -> undecided (states {seq}; best split leaves {best} points out, splits {js})")
        return res
    res["split"], res["bad"] = js, best
    line = line_fit([(t, f) for (t, f, _), s in zip(pts[:min(js)], seq) if s == "D" and f <= FIT_MAX_DB])

    def lower(t, f):
        return min(f, float(np.polyval(line, t))) if line is not None else f

    d_idx = [i for i in range(min(js)) if seq[i] == "D"]
    s_idx = [i for i in range(max(js), len(seq)) if seq[i] == "S"]
    if not d_idx and min(js) == 0:
        # 最初の点から持続の段なら、SL はその深さまでのどれか（最初の点の前に SL に着いた音もある）
        res["sl"] = [s for s in range(16) if 3 * s <= pts[s_idx[0]][2] + SL_TOL]
    elif not s_idx and max(js) == len(seq):
        t, f, _ = pts[d_idx[-1]]
        # 減衰の段にいる間は SL 0 ではない（SL 0 ならアタックの直後に持続の段に移る）ので、下限は 1 より下げない
        res["sl_min"] = max(1, int(math.floor((lower(t, f) - SL_TOL) / 3)) + 1)
    elif d_idx and s_idx:
        t0, f0, _ = pts[d_idx[-1]]
        # 見分ける探り音色は、持続の段なら替えた時点の深さで止まる。替える書き込みが遅れても、その深さは SL × 3dB より浅くならない
        hi = pts[s_idx[0]][2]
        lo = lower(t0, f0)
        res["sl"] = [s for s in range(1, 16) if lo - SL_TOL < 3 * s <= hi + SL_TOL]
    if res["sl"] == []:
        # 並びと深さが食い違う（減衰の段の後の持続の段が、減衰の段より浅い）。決めない
        res["sl"] = None
    log(f"    -> states {seq} (split {js}, {best} out); SL {res['sl']}; SL at least {res['sl_min']}")
    return res


def check(v, res):
    sl = v["C.SL"]
    if res["sl"] is None and res["sl_min"] is None:
        return "undecided"
    if res["sl"] is not None:
        return "hit" if res["sl"] == [sl] else ("set" if sl in res["sl"] else "MISS")
    return "hit" if sl >= res["sl_min"] else "MISS"


def main(argv=None):
    ap = argparse.ArgumentParser(description="キャリアの減衰の段と持続の段を見分け、線の音色の SL を読む")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("truth")
    tr.add_argument("--seed", required=True)
    tr.add_argument("--truths", required=True)
    rm = sub.add_parser("rom")
    rm.add_argument("--lines", required=True, help="音色:速さ:KSR を , で並べる（15 段の「線」）")
    for p in (tr, rm):
        p.add_argument("--engine", required=True)
        p.add_argument("--port")
        p.add_argument("--device")
        p.add_argument("--out")
        p.add_argument("--json")
    ag = sub.add_parser("again")
    ag.add_argument("--json-in", action="append", required=True)
    args = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    tally = {}

    def judge(name, v, points, drop):
        log(name)
        res = decide(points, drop, log)
        if isinstance(v, dict):
            c = check(v, res)
            tally[c] = tally.get(c, 0) + 1
            log(f"    truth SL {v['C.SL']}: {c}")
        return res

    if args.cmd == "again":
        for path in args.json_in:
            es = json.loads(Path(path).read_text(encoding="utf-8"))
            drop = drop_level([e["points"] for e in es])
            log(f"{path}: drop {drop}")
            for e in es:
                judge(e["name"], e.get("truth"), [tuple(p) for p in e["points"]], drop)
        log(f"tally {tally}")
        return 0
    table = {k: (v * 1.0 if v is not None else None) for k, v in mf.rate_table(args.engine, mr.TABLE).items()}
    entries = []
    if args.cmd == "truth":
        for k in (int(s) for s in args.truths.split(",")):
            v, form, r = st_truth(args.seed, k)
            entries.append((k, v, form, r, v["C.KR"]))
    else:
        for item in args.lines.split(","):
            k, r, kr = (int(s) for s in item.split(":"))
            entries.append((k, k, "line", r, kr))
    items = []
    for k, v, form, r, kr in entries:
        b, slope = pick_block(table, r, kr)
        items.append((v, b, [round(lv / slope, 4) for lv in LEVELS_DB]))
    sg, plan = song(items)
    if args.out:
        wav = Path(args.out)
        mf.record_if_needed(sg, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
    else:
        rate, left, _ = vgm2wav.render(vgm.read(sg.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
        x = np.array(left, dtype=float)
    x = x - np.median(x)
    # 曲の頭の音（基準の音）の立ち上がりで、録音と曲の時刻のずれを 1 つ決める。hw_notes_at は、減衰の段で 45dB まで落ちる音が短い区間に
    # 割れると、ずれの候補を取り違えた（実チップの h1 の 1 本で、基準の音が 3 個中 1 個しか割り当てられなかった）
    onsets = hwcheck.find_onsets(x, rate)
    if not onsets:
        raise SystemExit("no onsets in the recording")
    shift = onsets[0] / rate - plan[0][3]
    refs = [t + shift for i, kind, ts, t in plan if kind == "ref"]
    off = [min(abs(o / rate - r) for o in onsets) for r in refs]
    log(f"shift {shift:.3f} s; reference notes start within {max(off) * 1000:.1f} ms of the plan")
    got = measure(x, rate, plan, shift)
    drop = drop_level(list(got.values()))
    log(f"drop {drop}")
    out = []
    for i, ((k, v, form, r, kr), (_, b, _)) in enumerate(zip(entries, items)):
        if isinstance(v, dict):
            name = (f"truth {k} ({form}): AR {v['C.AR']} DR {v['C.DR']} SL {v['C.SL']} KSR {v['C.KR']} EGT {v['C.EG']} RR {v['C.RR']} "
                    f"(line {r}/{kr}, block {b})")
        else:
            name = f"patch {k} (line {r}/{kr}, block {b})"
        res = judge(name, v, got[i], drop)
        out.append({"key": k, "name": name, "block": b, "line": [r, kr], "drop": drop, "points": got[i],
                    "truth": {n: v[n] for n in ("C.AR", "C.DR", "C.SL", "C.KR", "C.EG", "C.RR")} if isinstance(v, dict) else None,
                    "states": res["states"], "sl": res["sl"], "sl_min": res["sl_min"]})
    if tally:
        log(f"tally {tally}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
