"""リズムの HH・SD・TOM・CYM の KSL を、ブロックごとの大きさを物差しのユーザー音色と比べて実チップの上で決める。

    py analysis/rhythmksl.py run --inst TOM --values AR,DR,SL,RR,EGT,KSR --port COMn --device N [--takes 2] [--reuse]
        [--out-dir DIR] [--json OUT.json]

物差しは rhythmfit.py で決めたエンベロープの値のユーザー音色で、KSL = 0〜3 に振る。ブロック BLOCKS（F-Num 290）ごとに、的と物差しを
頭から SPAN の大きさ（電力の平均の dB）で比べ、差（的 − 物差し）を出す。正しい KSL なら差はブロックによらず一定になる（一定の差は、
的が RO、物差しが MO を通る違い）。差のブロックをまたいだ標準偏差が最小の KSL を選び、次点の標準偏差がその TIE 倍より小さければ決まらない
とする。TAKES 回で同じ値のときだけ決まったとする。TOM の物差しは録音と同じ周波数（MULT 5）にするので、アナログ段の周波数特性は
打ち消せると見る（RO と MO が同じアナログ段を通るなら）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import rhythmfit as rf  # noqa: E402

BLOCKS = [1, 2, 3, 4, 5, 6, 7]
REFS = 3
RULERS = 2
SPAN = (0.002, 0.02)
TIE = 2.0


def notes_for(values):
    patch = {name: values[key] for key, name in rf.NAMES}
    notes = []
    for block in BLOCKS:
        notes += [("target", block, {}, rf.HOLD, rf.GAP)] * REFS
        for k in range(4):
            notes += [("ruler", block, dict(patch, **{"C.KSL": k}), rf.HOLD, rf.GAP)] * RULERS
    return notes


def run_take(inst, values, args, stem, log):
    runner = rf.Runner(inst, args, log)
    notes = notes_for(values)
    take = runner.record(notes, stem)
    tau = np.arange(*SPAN, rf.STEP)
    diffs = {k: {} for k in range(4)}
    levels = {}
    for block in BLOCKS:
        win = rf.window(inst, block)
        tgt = [i for i, n in enumerate(notes) if n[1] == block and n[0] == "target"]
        t_level = float(np.mean(take.curve(tgt, tau, win)))
        levels[block] = {"target": t_level}
        for k in range(4):
            rul = [i for i, n in enumerate(notes) if n[1] == block and n[0] == "ruler" and n[2]["C.KSL"] == k]
            r_level = float(np.mean(take.curve(rul, tau, win)))
            levels[block][k] = r_level
            diffs[k][block] = t_level - r_level
    spread = {k: float(np.std(list(d.values()))) for k, d in diffs.items()}
    order = sorted(spread, key=spread.get)
    best = order[0]
    tie = spread[order[1]] < TIE * max(spread[best], 0.1)
    log(f"    KSL = {best} (spread {spread[best]:.2f} dB, next KSL {order[1]} {spread[order[1]]:.2f} dB)" + (" -> tie, not decided" if tie else ""))
    for k in range(4):
        log(f"      KSL {k}: target - ruler by block " + " ".join(f"{b}:{d:+.1f}" for b, d in diffs[k].items()))
    return {"best": best, "tie": tie, "spread": spread, "diffs": diffs, "levels": levels}


def main(argv=None):
    ap = argparse.ArgumentParser(description="リズムの音の KSL を、ブロックごとの大きさを物差しと比べて決める")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rn = sub.add_parser("run")
    rn.add_argument("--inst", required=True, choices=sorted(rf.INST))
    rn.add_argument("--values", required=True, help="rhythmfit.py で決めた AR,DR,SL,RR,EGT,KSR")
    rn.add_argument("--port", required=True)
    rn.add_argument("--device", required=True)
    rn.add_argument("--takes", type=int, default=2)
    rn.add_argument("--reuse", action="store_true")
    rn.add_argument("--out-dir", default=str(ROOT / "out" / "hw" / "rhythmksl"))
    rn.add_argument("--json")
    args = ap.parse_args(argv)
    keys = [k for k, _ in rf.NAMES]
    values = dict(zip(keys, (int(v) for v in args.values.split(","))))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(s):
        print(s, flush=True)

    takes = []
    for n in range(args.takes):
        log(f"{args.inst} take {n + 1}")
        takes.append(run_take(args.inst, values, args, out_dir / f"{args.inst}_t{n + 1}", log))
    bests = [t["best"] for t in takes]
    decided = bests[0] if all(b == bests[0] for b in bests) and not any(t["tie"] for t in takes) else None
    log(f"{args.inst}: KSL " + (str(decided) if decided is not None else f"not decided ({bests})"))
    if args.json:
        Path(args.json).write_text(json.dumps({"inst": args.inst, "values": values, "takes": takes, "decided": decided},
                                              indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
