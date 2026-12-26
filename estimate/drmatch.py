"""drearly の早い点の曲線を、DR だけを振った模型の曲線と比べて、キャリアの速い DR を選ぶ。

    py estimate/drmatch.py truth --engine DLL [--cache C.json] J1.json [J2.json ...]                          # 確かめ（正解の値を入れる）
    py estimate/drmatch.py rom --engine DLL --known AR,SL,KSR,EGT,RR [--cache C.json] J1.json [J2.json ...]    # 内蔵音色

J は drearly の JSON（音色 1 つ）。1 本ずつ当てる。AR・SL・KSR・EGT・RR は別の測り方で分かっている値を入れる（truth は JSON の正解）。持続の段で
止まる音は EGT 1・RR 0 として描けばよい（比べるのは 60ms まで）。模型は探り音色と同じ形のユーザー音色（モジュレータ TL 63）で、DR を DRS の
範囲で振り、drearly と同じ曲を描く。的の曲線の最小の点（アタックの終わり）から TMAX までの点で、模型との差の RMS を取る。アタックの途中の点は、
実チップでは EG の位相で毎回ずれ、模型ではずれないので使わない。最良の RMS が PASS_RMS の内で、次点が最良の MARGIN 倍以上なら決める。
描いた曲線は --cache に貯め、次から使い回す（1 本の描画に約 20 秒）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "harness"))
import drearly  # noqa: E402
import drfreeze as dr  # noqa: E402
import modfit as mf  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

DRS = (3, 12)
TMAX = 0.06
MAX_DB = 25.0
PASS_RMS = 0.6
MARGIN = 1.5


def model_curve(engine, known, d):
    ar, sl, ksr, egt, rr = known
    v = dict(mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63, "C.KSL": 0,
                              "C.AR": ar, "C.DR": d, "C.SL": sl, "C.KR": ksr, "C.EG": egt, "C.RR": rr})
    sg, plan = dr.song([v])
    rate, left, _ = vgm2wav.render(vgm.read(sg.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
    x = np.array(left, dtype=float)
    x = x - np.median(x)
    out, refs = {}, {}
    for i, b, ts, t in plan:
        if ts is None:
            refs[b] = dr.level_db(x, rate, t + dr.REF_HOLD)
    for i, b, ts, t in plan:
        if ts is not None:
            out.setdefault(b, {})[ts] = refs[b] - dr.level_db(x, rate, t + ts + dr.AFTER)
    return out


def rms_to(target, model):
    diffs = []
    for b, c in target.items():
        pts = sorted((t, a) for t, a in c.items() if t <= TMAX)
        if pts:
            head = pts[:len(pts) // 2 + 1]
            amin = min(a for _, a in head)
            pts = pts[max(i for i, (_, a) in enumerate(head) if a == amin):]
        for t, a in pts:
            if a <= MAX_DB and t in model.get(b, {}) and model[b][t] <= MAX_DB:
                diffs.append(a - model[b][t])
    return float(np.sqrt(np.mean(np.square(diffs)))) if diffs else np.inf


def match(engine, cache, known, target, drs):
    res = {}
    for d in range(drs[0], drs[1] + 1):
        key = ",".join(str(v) for v in (known[0], d) + tuple(known[1:]))
        if key not in cache:
            cache[key] = {str(b): {str(t): a for t, a in c.items()} for b, c in model_curve(engine, known, d).items()}
        m = {int(b): {round(float(t), 4): a for t, a in c.items()} for b, c in cache[key].items()}
        res[d] = rms_to(target, m)
    order = sorted(res, key=res.get)
    best, second = order[0], order[1]
    got = best if res[best] <= PASS_RMS and res[second] >= MARGIN * res[best] else None
    return got, res, best, second


def match_ar(engine, cache, known, target, drs, ar_spread):
    """AR も known の AR ± ar_spread で振る（試し）。((AR, DR) か None, {(AR, DR): RMS}, 最良, 次点)"""
    res = {}
    for a in range(max(1, known[0] - ar_spread), min(15, known[0] + ar_spread) + 1):
        _, r, _, _ = match(engine, cache, (a,) + tuple(known[1:]), target, drs)
        res.update({(a, d): v for d, v in r.items()})
    order = sorted(res, key=res.get)
    best, second = order[0], order[1]
    got = best if res[best] <= PASS_RMS and res[second] >= MARGIN * res[best] else None
    return got, res, best, second


def main(argv=None):
    ap = argparse.ArgumentParser(description="drearly の早い点の曲線を模型と比べて、キャリアの速い DR を選ぶ")
    ap.add_argument("cmd", choices=["truth", "rom"])
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--known", help="rom: AR,SL,KSR,EGT,RR")
    ap.add_argument("--drs", default=f"{DRS[0]}-{DRS[1]}")
    ap.add_argument("--dr-spread", type=int, help="truth: DR を正解 ± これだけで振る（--drs の代わり）")
    ap.add_argument("--ar-spread", type=int, default=0, help="AR も既知の値 ± これだけで振る（試し）")
    ap.add_argument("--cache")
    args = ap.parse_args(argv)
    if args.ar_spread:
        return main_ar(args)
    drearly.install()
    drs = tuple(int(v) for v in args.drs.split("-"))
    cache_path = Path(args.cache) if args.cache else None
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path and cache_path.exists() else {}
    tally = {}
    for p in args.jsons:
        e = json.loads(Path(p).read_text(encoding="utf-8"))[0]
        target = {int(b): {round(float(t), 4): a for t, a in c.items()} for b, c in e["curves"].items()}
        if args.cmd == "truth":
            v = e["truth"]
            known = (v["C.AR"], v["C.SL"], v["C.KR"], v["C.EG"], v["C.RR"])
        else:
            known = tuple(int(x) for x in args.known.split(","))
        got, res, best, second = match(args.engine, cache, known, target, drs)
        line = " ".join(f"{d}:{r:.2f}" for d, r in sorted(res.items()))
        verdict = ""
        if args.cmd == "truth":
            verdict = "undecided" if got is None else ("hit" if got == v["C.DR"] else "MISS")
            tally[verdict] = tally.get(verdict, 0) + 1
            verdict = f" (truth DR {v['C.DR']}: {verdict})"
        print(f"{Path(p).stem}: known AR,SL,KSR,EGT,RR {known}; rms {line}; best DR {best} ({res[best]:.2f}), next {second} "
              f"({res[second]:.2f}) -> DR {got}{verdict}", flush=True)
        if cache_path:
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
    if tally:
        print(f"tally {tally}", flush=True)
    return 0


def main_ar(args):
    drearly.install()
    cache_path = Path(args.cache) if args.cache else None
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path and cache_path.exists() else {}
    tally = {}
    for p in args.jsons:
        e = json.loads(Path(p).read_text(encoding="utf-8"))[0]
        target = {int(b): {round(float(t), 4): a for t, a in c.items()} for b, c in e["curves"].items()}
        if args.cmd == "truth":
            v = e["truth"]
            known = (v["C.AR"], v["C.SL"], v["C.KR"], v["C.EG"], v["C.RR"])
        else:
            known = tuple(int(x) for x in args.known.split(","))
        if args.dr_spread is not None and args.cmd == "truth":
            drs = (max(1, v["C.DR"] - args.dr_spread), min(15, v["C.DR"] + args.dr_spread))
        else:
            drs = tuple(int(x) for x in args.drs.split("-"))
        got, res, best, second = match_ar(args.engine, cache, known, target, drs, args.ar_spread)
        verdict = ""
        if args.cmd == "truth":
            want = (v["C.AR"], v["C.DR"])
            verdict = "undecided" if got is None else ("hit" if got == want else "MISS")
            tally[verdict] = tally.get(verdict, 0) + 1
            tally["argmin right" if best == want else "argmin wrong"] = tally.get("argmin right" if best == want else "argmin wrong", 0) + 1
            verdict = f" (truth AR,DR {want}: {verdict})"
        print(f"{Path(p).stem}: best AR,DR {best} ({res[best]:.2f}), next {second} ({res[second]:.2f}) -> {got}{verdict}", flush=True)
        if cache_path:
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
    if tally:
        print(f"tally {tally}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
