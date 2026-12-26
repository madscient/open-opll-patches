"""モジュレータが減衰の段にいるか持続の段にいるかを替える探り音色で見分け、モジュレータの SL を読む（stageprobe.py のモジュレータ版）。

    py estimate/modstage.py truth --seed S --truths 1,...,12 --engine DLL [--port P --device N --out REC.wav] [--json OUT]
    py estimate/modstage.py rom --rom-json A.json[,B.json] --engine DLL --port P --device N --out REC.wav [--patches 1,...] [--probe-fb FB] [--json OUT]

探り音色は、音色の MULT・FB・DM・DC を写し、キャリアは止める形（AR 15・DR 0・SL 0・EGT 1）にする。モジュレータは 2 つ。
止める形（modfit.eg_probe。AR 0・DR 0・SL 0・EGT 1・TL 0）は、替えた時点の減衰 L_F で止まる。見分ける形（DR 15・SL 15）は、減衰の段にいれば
SL 15（45dB）まで一気に下がって止まり、持続の段にいれば EGT 1 で L のまま止まる（持続の段から減衰の段には戻らない。模型の読み）。
L は、探り音色の TL を 0〜63 に振った候補（modfit.eg_after）の線と比べて TL の段（0.75dB）で読む（modfit.eg_measure と同じ）。見分ける形の L_S が
L_F と同じなら持続の段、L_S だけが深い所に落ちれば減衰の段。移った前後の 2 点の L で SL × 4（TL の段）を挟む。
替えた時刻は予定の時刻を使う（MGA の経路）。答えの分かる音色はユーザー音色どうしの切り替えで、8 個の書き込みが 1 個ずつ効くので、
EGT（00h・01h）を先に、SL（06h・07h）を DR（04h・05h）より先に書く（stageprobe と同じ理由）。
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
import opllpatch as op  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

R = vgm.VGM_RATE
# 速く減衰するモジュレータは 0.05 秒までに SL に着くことがあるので、早い所を細かく置く
TS = [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.065, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0]
BLOCK = mf.BLOCK
TAIL, GAP = mf.EG_TAIL, mf.EG_GAP
WRITE_ORDER = (0, 1, 2, 3, 6, 7, 4, 5)
# 止まった減衰が 0.375dB（EG の 1 段）の奇数倍だと TL（0.75dB 刻み）の候補では描けず、線の多い音は合わない（modfit.TL_OFFSETS と同じ）。
# 1 つの時刻につき少しずらした切り替えを並べ、合ったものを採る（実チップの YM2423 で、21 点中 11 点が合わなかった内蔵音色があった）
OFFSETS = mf.TL_OFFSETS
SUS_TOL = 2          # |L_S − L_F| がこれ（TL の段）の内なら持続の段
DEC_MIN = 56         # L_S がこれより深く、L_F より DEC_GAP 以上深ければ減衰の段（SL 15 の 45dB は TL の 60 段。模型で 60.0〜60.5 に出た）
DEC_GAP = 6
SEEN_MAX = 50        # L_F がこれより深い点は決めない（減衰の段の L_S との差が DEC_GAP に届かない）
MAX_BAD = 2
SL_TOL = 1           # SL × 4 を挟む L の許す差（TL の段）
FORMS = ["a", "b", "knee", "c"]


def ms_truth(seed, k):
    """確かめに使う乱数のユーザー音色。モジュレータは 1 本の線（速さ r 2〜7）の 4 つの形を k で回す（stageprobe.st_truth のモジュレータ版）。
    a: SL 0・EGT 0・RR = r、b: DR = r・SL 1〜9・EGT 0・RR = r、knee: DR = r・SL 1〜9・EGT 1、c: DR = r・SL 13〜15。
    TL 8〜24、KSR は乱数。キャリアは平ら。モジュレータは AR 15（キーオンで一気に終わる）に限る。ユーザー音色どうしの切り替えでは、
    アタックの途中で替えると、SL 15（06h）を書いてから AR 0（04h）を書くまでの間にアタックが終わり、SL 15 のまま減衰の段に入って落ちうる
    （04h を先に書けば、今度は減衰の段の音が元の SL まで落ちる）。内蔵音色は 30h の 1 個の書き込みで替わるので、この競り合いは無い"""
    rng = random.Random(f"modstage-{seed}-{k}")
    form = FORMS[k % len(FORMS)]
    r = rng.randrange(2, 8)
    v = dict(mf.HOLD_BASE, **{"C.ML": rng.choice(mf.MULTS), "M.ML": rng.choice(mf.MULTS), "M.FB": rng.randrange(8),
                              "M.DM": rng.randrange(2), "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 25),
                              "M.AR": 15, "M.KR": rng.randrange(2)})
    if form == "a":
        v.update({"M.DR": rng.randrange(1, 16), "M.SL": 0, "M.EG": 0, "M.RR": r})
    elif form == "b":
        v.update({"M.DR": r, "M.SL": rng.randrange(1, 10), "M.EG": 0, "M.RR": r})
    elif form == "knee":
        v.update({"M.DR": r, "M.SL": rng.randrange(1, 10), "M.EG": 1, "M.RR": rng.randrange(16)})
    else:
        v.update({"M.DR": r, "M.SL": rng.randrange(13, 16), "M.EG": rng.randrange(2), "M.RR": rng.randrange(16)})
    return v, form, r


# 鍵盤を離したモジュレータは速さ 0 で、その大きさのまま残る（模型の OPLL_EnvelopeGenerate の速さの所も同じ）。残ったまま次のキーオンが
# 来ると、速さ 12 でいったん沈めてからアタックに入るので、アタックの始まりが前の音の残り方でずれる。各音の前にこの音色を音量 15 で
# 短く鳴らし、モジュレータを DR 15・SL 15・EGT 0・RR 15 で減衰の値の一番深い所まで落としておく
KILL = dict(mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63, "M.AR": 15, "M.DR": 15, "M.SL": 15,
                             "M.EG": 0, "M.RR": 15, "C.EG": 1, "C.RR": 15})
KILL_LEAD, KILL_HOLD = 0.2, 0.05


def probes(pair, fb, dm, dc):
    freeze = mf.eg_probe(pair, fb, dm, dc)
    return {"freeze": freeze, "stage": dict(freeze, **{"M.DR": 15, "M.SL": 15})}


def song(items):
    """items [(音色, 探り音色の dict {'freeze','stage'})]。時刻ごと・ずらしごとに 2 つの探り音色に替える音を鳴らす。
    (曲, [(番号, 種類, 時刻, ずらし, 予定の頭)])"""
    key = (BLOCK << 1) | (mf.FNUM >> 8)
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF)]
    t = mf.HW_LEAD
    plan = []
    kill = op.encode(KILL)
    for i, (v, pr) in enumerate(items):
        for ts in TS:
            for o in OFFSETS:
                for kind in ("freeze", "stage"):
                    regs = op.encode(pr[kind])
                    tk = round((t - KILL_LEAD) * R)
                    ev += [(tk, j, b) for j, b in enumerate(kill)] + [(tk, 0x30, 0x0F), (tk, 0x20, 0x10 | key),
                                                                       (round((t - KILL_LEAD + KILL_HOLD) * R), 0x20, key)]
                    pre = round((t - 0.1) * R)
                    at = round((t + ts + o) * R)
                    if isinstance(v, dict):
                        ev += [(pre, j, b) for j, b in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
                        ev += [(at, j, regs[j]) for j in WRITE_ORDER]
                    else:
                        ev += [(pre, j, b) for j, b in enumerate(regs)] + [(pre, 0x30, v << 4), (at, 0x30, 0x00)]
                    hold = ts + o + TAIL
                    ev += [(pre, 0x20, key), (round(t * R), 0x20, 0x10 | key), (round((t + hold) * R), 0x20, key)]
                    plan.append((i, kind, ts, o, t))
                    t += hold + GAP
    ev.append((round(t * R), 0x0F, 0x00))
    return mf.write_events(ev, t), plan


def pick(by_offset):
    """{ずらし: {'freeze': (L, 誤差), 'stage': (L, 誤差)}} から (時刻のずらし, L_F, L_S)。両方が合ったずらしのうち、最も小さいずらしを採る
    （誤差で選ぶと大きいずらしが採られやすく、最初の点が遅れて、速く SL に着く音の減衰の段を見落とした。模型の m3 の 2）。そろわなければ、
    形ごとに最も小さい合ったずらしを採る（時刻の違いは OFFSETS の幅の内）。どちらかが合わなければ L は None"""
    both = [o for o, d in by_offset.items() if d["freeze"][0] is not None and d["stage"][0] is not None]
    if both:
        o = min(both)
        return o, by_offset[o]["freeze"][0], by_offset[o]["stage"][0]
    best = {}
    for kind in ("freeze", "stage"):
        fits = [(o, o) for o, d in by_offset.items() if d[kind][0] is not None]
        best[kind] = min(fits) if fits else None
    if best["freeze"] is None or best["stage"] is None:
        return 0.0, None, None
    of, os_ = best["freeze"][1], best["stage"][1]
    return (of + os_) / 2, by_offset[of]["freeze"][0], by_offset[os_]["stage"][0]


def find_shift(x, rate, keyons, search=(-2.0, 4.0)):
    """録音と曲の時刻のずれ。1ms ごとの大きさの立ち上がり（前後 5 区画の差）を、予定のキーオンの位置で足し合わせ、和が最大になるずれを取る。
    最初の立ち上がりで決める形（hwcheck.find_onsets）は、離した後の解放が長い内蔵音色で音の間が静かにならず、最初の音を拾えずに 1.5 秒
    取り違えた（実チップの YM2423、内蔵音色 1 が頭の曲）"""
    w = max(1, int(0.001 * rate))
    k = len(x) // w
    lv = 20 * np.log10(np.sqrt(np.mean(x[:k * w].reshape(k, w) ** 2, axis=1)) + 1e-12)
    rise = np.zeros(k)
    rise[5:-5] = lv[10:] - lv[:-10]
    idx = np.round(np.asarray(keyons) * rate / w).astype(int)
    best, best_s = -np.inf, 0
    for s in range(int(search[0] * rate / w), int(search[1] * rate / w)):
        j = idx + s
        # 音を録音の外に落とすずれは数えない。落とした音の分だけ和が変わり、録り始めの余計な立ち上がりに引かれて最初の 3 音が録音の前に
        # 出るずれを選んだ（YMF281 の 5）
        if j.min() < 0 or j.max() >= k:
            continue
        score = rise[j].sum()
        if score > best:
            best, best_s = score, s
    return best_s * w / rate


def read_l(x, rate, t_switch, after):
    """替えた時刻から 0.05 秒の窓の線を、TL を振った候補 after と比べた L（TIE の内の TL の平均）と誤差。合わなければ (None, 誤差)"""
    va = mf.line_vector(x, rate, t_switch + 0.05, mf.unit_of(BLOCK))
    sa = sorted(((mf.distance(va, g), cb) for cb, g in after.items()), key=lambda s: s[0])
    if sa[0][0] > mf.FIT_MAX:
        return None, round(sa[0][0], 2)
    near = [cb[5] for e, cb in sa if e <= sa[0][0] + mf.TIE]
    return float(np.mean(near)), round(sa[0][0], 2)


def decide(points, log):
    """[(時刻, L_F, L_S)] から {'states', 'split', 'bad', 'sl', 'sl_min'}"""
    pts = [p for p in points if p[1] is not None and p[2] is not None]
    if len(pts) < 4:
        log("    -> undecided (too few points)")
        return {"states": "", "split": None, "bad": None, "sl": None, "sl_min": None}
    # アタックの途中の点（L_F が最小になる前）を捨てる。最小が並ぶときは最初の位置で切る（最初の点の前に SL に着いた音は L_F が全部同じで、
    # 最後の位置で切ると、減衰の段の最初の点を捨てた。模型の m1 の 6）
    fs = [f for _, f, _ in pts]
    head = fs[:len(fs) // 2 + 1]
    i_min = head.index(min(head))
    pts = pts[i_min:]
    states = []
    for t, f, s in pts:
        if f > SEEN_MAX:
            states.append("?")
        elif abs(s - f) <= SUS_TOL:
            states.append("S")
        elif s >= DEC_MIN and s - f >= DEC_GAP:
            states.append("D")
        else:
            states.append("?")
    seq = "".join(states)
    log("    points " + " ".join(f"{t}:{f:.0f}/{s:.0f}{q}" for (t, f, s), q in zip(pts, states)))
    res = {"states": seq, "split": None, "bad": None, "sl": None, "sl_min": None}
    # 深い所の「?」（モジュレータが見えない）は並びの後ろに寄る。境目は、見える点（? 以外）だけで数える
    seen = [i for i, q in enumerate(seq) if q != "?"]
    sseq = "".join(seq[i] for i in seen)
    cost = [sum(q != "D" for q in sseq[:j]) + sum(q != "S" for q in sseq[j:]) for j in range(len(sseq) + 1)]
    best = min(cost)
    js = [j for j, c in enumerate(cost) if c == best]
    if not sseq or best > MAX_BAD or max(js) - min(js) > 2:
        log(f"    -> undecided (states {seq})")
        return res
    res["split"], res["bad"] = js, best
    d_idx = [seen[i] for i in range(min(js)) if sseq[i] == "D"]
    s_idx = [seen[i] for i in range(max(js), len(sseq)) if sseq[i] == "S"]
    if not d_idx and min(js) == 0:
        # 最初の点から持続の段なら、SL はその深さまでのどれか（最初の点の前に SL に着いた音もある）
        res["sl"] = [s for s in range(16) if 4 * s <= pts[s_idx[0]][2] + SL_TOL]
    elif not s_idx and max(js) == len(sseq):
        lo = pts[d_idx[-1]][1]
        # 減衰の段にいる間は SL 0 ではない（SL 0 ならアタックの直後に持続の段に移る）ので、下限は 1 より下げない（DR 0 で減衰の段にとどまる
        # 音は L が 0 のまま）
        res["sl_min"] = max(1, int(np.floor((lo - SL_TOL) / 4)) + 1)
    elif d_idx and s_idx:
        lo, hi = pts[d_idx[-1]][1], pts[s_idx[0]][2]
        res["sl"] = [s for s in range(1, 16) if lo - SL_TOL < 4 * s <= hi + SL_TOL]
    if res["sl"] == []:
        # 並びと深さが食い違う（減衰の段の後の持続の段が、減衰の段より浅い）。決めない
        res["sl"] = None
    log(f"    -> states {seq} (split {js}, {best} out); SL {res['sl']}; SL at least {res['sl_min']}")
    return res


def check(v, res):
    sl = v["M.SL"]
    if res["sl"] is None and res["sl_min"] is None:
        return "undecided"
    if res["sl"] is not None:
        return "hit" if res["sl"] == [sl] else ("set" if sl in res["sl"] else "MISS")
    return "hit" if sl >= res["sl_min"] else "MISS"


def main(argv=None):
    ap = argparse.ArgumentParser(description="モジュレータの減衰の段と持続の段を見分け、モジュレータの SL を読む")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("truth")
    tr.add_argument("--seed", required=True)
    tr.add_argument("--truths", required=True)
    rm = sub.add_parser("rom")
    rm.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    rm.add_argument("--rom-json", required=True, help="組・FB・DM・DC を取る JSON（modfit rom か b0fit rom。カンマで区切って複数）")
    rm.add_argument("--probe-fb", type=int, help="探り音色の FB を音色の FB の代わりにこの値にする（FB 7・TL 0 の音色は線が揺れて読めない）")
    for p in (tr, rm):
        p.add_argument("--engine", required=True)
        p.add_argument("--port")
        p.add_argument("--device")
        p.add_argument("--out")
        p.add_argument("--json")
    args = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    entries = []
    if args.cmd == "truth":
        for k in (int(s) for s in args.truths.split(",")):
            v, form, r = ms_truth(args.seed, k)
            entries.append((k, v, f"truth {k} ({form}): DR {v['M.DR']} SL {v['M.SL']} KSR {v['M.KR']} EGT {v['M.EG']} RR {v['M.RR']} "
                                  f"TL {v['M.TL']} (MULT {(v['C.ML'], v['M.ML'])} FB {v['M.FB']})",
                            ((v["C.ML"], v["M.ML"]), v["M.FB"], v["M.DM"], v["C.DC"])))
    else:
        js = args.rom_json.split(",")
        for k in (int(s) for s in args.patches.split(",")):
            d = mf.decided_sets(js, k)
            if d is None or d[0] is None or len(d[2]) != 1 or len(d[3]) != 1 or not d[1]:
                log(f"patch {k}: the pair, FB, DM or DC is not decided ({d}); skipped")
                continue
            # 探り音色の FB は、候補（eg_after）と同じ値なら音色の FB でなくてよい。決まらないときは 5〜13 段と同じく集合の最初の値を使う
            # （YM2413B の 12 は 0〜7。FB 6〜7 を TL 0 で鳴らすと b0 の C と同じく線が揺れる）
            if len(d[1]) != 1:
                log(f"patch {k}: FB not decided {d[1]}; the probes use FB {d[1][0]}")
            fb = d[1][0] if args.probe_fb is None else args.probe_fb
            entries.append((k, k, f"patch {k}", (d[0], fb, d[2][0], d[3][0])))
    items = [(v, probes(*vals)) for _, v, _, vals in entries]
    sg, plan = song(items)
    if args.out:
        wav = Path(args.out)
        mf.record_if_needed(sg, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
    else:
        rate, left, _ = vgm2wav.render(vgm.read(sg.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
        x = np.array(left, dtype=float)
    x = x - np.median(x)
    shift = find_shift(x, rate, sorted({p[4] for p in plan}))
    log(f"shift {shift:.3f} s")
    out, tally = [], {}
    for i, (k, v, name, vals) in enumerate(entries):
        after = mf.eg_after(args.engine, items[i][1]["freeze"], BLOCK)
        got = {}
        for j, kind, ts, o, t in plan:
            if j == i:
                got.setdefault(ts, {}).setdefault(o, {})[kind] = read_l(x, rate, t + ts + o + shift, after)
        points = []
        for ts in TS:
            o, lf, ls = pick(got[ts])
            points.append((round(ts + o, 4), lf, ls))
        # ずらしで隣の時刻と前後が入れ替わることがあるので、実際の時刻で並べる
        points.sort(key=lambda p: p[0])
        log(name)
        res = decide(points, log)
        e = {"key": k, "name": name, "values": [list(vals[0])] + list(vals[1:]), "points": points,
             "errors": {str(ts): {str(o): [d["freeze"][1], d["stage"][1]] for o, d in got[ts].items()} for ts in TS}, **res}
        if isinstance(v, dict):
            c = check(v, res)
            tally[c] = tally.get(c, 0) + 1
            log(f"    truth SL {v['M.SL']}: {c}")
            e["truth"] = {n: v[n] for n in ("M.DR", "M.SL", "M.KR", "M.EG", "M.RR", "M.TL")}
        out.append(e)
    if tally:
        log(f"tally {tally}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
