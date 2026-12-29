"""模型の VRC7 で、内蔵音色とその値のユーザー音色の音を、標本ごとに引いて数える。値が正しければ、差は全部 0 になる。

    py estimate/samplediff.py V.json --dir D [--patches 1,...,15] [--try "欄=値,…;欄=値,…"] [--json OUT]

模型では、対の録音（pairdiff.py record）と、2 音とも内蔵音色にした録音（--null）の書き込みの時刻が同じになるので、2 つの WAV をそのまま引ける。実チップでは使えない。
条件は次の 5 つで、どれも 2 対ずつ:
  S         短い音（0.18 秒）、ブロック 0〜7
  L         長い音（1.6 秒）、ブロック 1・3・5・7
  13@0.06、10@0.25、9@0.01   内蔵音色 13・10・9 で鳴らし始め、その秒数の後に替えた短い音、ブロック 2・4・6
差の出た音の数と、いちばん大きい差（内蔵音色の音の山からの dB）、キーオン（替えた音では替えた時）から差が出始めるまでの時間を出す。
--try は、V.json の値の代わりに、欄を替えた候補を順に比べる（; で並べる。書き方は pairturns.py の候補と同じ）。録音の読みで候補が残った欄を、差が全部 0 になるかで選ぶため。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "analysis", HERE.parent / "harness"):
    sys.path.insert(0, str(d))
import hwcheck  # noqa: E402
import pairdiff as p  # noqa: E402
import regimage as ri  # noqa: E402
from pairturns import change  # noqa: E402

PORT = "MODEL:VRC7"
CASES = {"S": [], "L": ["--length", "L", "--blocks", "1,3,5,7"], **{c: ["--first", c, "--blocks", "2,4,6"] for c in ("13@0.06", "10@0.25", "9@0.01")}}
BEFORE, AFTER = 0.012, 0.06          # 1 音の区間。キーオンのこの秒数前から、次の音のこの秒数前（次の音の用意が始まる前）まで


def count(x, y, rate, plan):
    """x と、内蔵音色だけの y の、音ごとの差。plan は pairdiff.song の並び"""
    n = min(len(x), len(y))
    d = np.abs(x[:n] - y[:n])
    notes, worst, first = 0, [], []
    for row, end in zip(plan, [q[4] for q in plan[1:]] + [n / rate + AFTER]):
        k, _, rom, _, t = row
        if k == 0 or rom:
            continue
        notes += 1
        a, b = int((t - BEFORE) * rate), min(n, int((end - AFTER) * rate))
        if d[a:b].max(initial=0) > 0:
            worst.append(d[a:b].max() / max(1e-9, np.abs(y[a:b]).max()))
            first.append(1000 * (np.flatnonzero(d[a:b])[0] / rate - BEFORE))
    return {"notes": notes, "different": len(worst), "worst_db": round(20 * np.log10(max(worst)), 1) if worst else None,
            "first_ms": round(min(first), 1) if first else None, "same": bool(d.max(initial=0) == 0)}


def compare(values, k, case, folder):
    waves = []
    for null in ([], ["--null"]):
        wav = folder / f"{k}_{case}{'_null' if null else ''}.wav"
        p.main(["record", "--values", str(values), "--patch", str(k), "--port", PORT, "--device", "0", "--out", str(wav), "--pairs", "2", *CASES[case], *null])
        rate, x = hwcheck.read_wav(str(wav))
        waves.append(np.asarray(x, dtype=np.float64))
    return count(*waves, rate, json.loads(wav.with_suffix(".notes.json").read_text(encoding="utf-8"))["plan"])


def candidates(path, k, tries, folder):
    """[(候補の名前, 値のファイル)]。tries が無ければ、元のファイルそのまま"""
    out = []
    for i, c in enumerate(tries):
        used = folder / f"{k}_try{i}.json"
        ri.write(used, {k: dict(json.loads(Path(path).read_text(encoding="utf-8"))[k], **change(c))})
        out.append((f"{k} {c}", used))
    return out or [(k, path)]


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="模型の VRC7 の内蔵音色とユーザー音色を、標本ごとに比べる")
    ap.add_argument("values")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--patches", default=",".join(map(str, range(1, 16))))
    ap.add_argument("--try", dest="tries", default="", metavar="FIELD=V,...;FIELD=V,...")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    folder = Path(args.dir)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, name, used in [(k, *q) for k in args.patches.split(",") for q in candidates(args.values, k, [c for c in args.tries.split(";") if c], folder)]:
        out[name] = {c: compare(used, int(k), c, folder) for c in CASES}
        print(f"patch {name}: " + "; ".join(f"{c} {r['different']} of {r['notes']} notes differ" + (f" (up to {r['worst_db']} dB, from {r['first_ms']} ms)" if r["different"] else "")
                                         + ("" if r["different"] or r["same"] else " (a difference outside the notes)") for c, r in out[name].items()), flush=True)
    good = [k for k, r in out.items() if all(e["same"] for e in r.values())]
    print(f"identical in every condition: {len(good)} of {len(out)} ({', '.join(good) or 'none'})")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
