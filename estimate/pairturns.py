"""対の比べ（pairdiff.py）を、対照と候補の値で交互に何度か録り、点の幅を並べる。1 回の録音の揺れを、値の違いと取り違えないため。

    py estimate/pairturns.py V.json --dir D --port P --device N JOB [JOB ...]

JOB は「音色:対:回数:候補;候補;…」。例: "11:S:2:null;now;C.AR=12;C.AR=14"、"6:13@0.06:4:null;now"
- 対: S（短い音）・L（長い音）・始めの内蔵音色@替えるまでの秒数（pairdiff.py record --first と同じ形）
- 候補: now は V.json の値、欄=値（, で並べる）はその欄を替えた値、null は 2 音とも内蔵音色にした対照

1 回ごとに候補を先頭から順に録るので、時刻とともに変わる揺れは、どの候補にも同じように入る。録音は D に「音色_対_候補_回」の名前で置き、同じコマンドを回し直すと使い回す。
点は、S と L では、差が雑音を越える量のいちばん大きい所（pairdiff.py now と同じ数。線を越えた所の数も出す）。途中で替えた対では、差が雑音を越える量の窓の平均（specdiff.py と同じ数）を、
高さの間で平均したもの。最後に、候補ごとの点の幅を並べる。候補の幅が対照の幅と重なれば、違いは見えていない。
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "analysis", HERE.parent / "harness"):
    sys.path.insert(0, str(d))
import modelhead as mh  # noqa: E402
import opllpatch as op  # noqa: E402
import pairdiff as p  # noqa: E402
import pairenv as pe  # noqa: E402
import regimage as ri  # noqa: E402
import specdiff as sd  # noqa: E402

CONDITIONS = {"S": [], "L": ["--length", "L", "--pairs", "4", "--blocks", "1,3,5,7"]}
SWITCHED = ["--pairs", "8", "--blocks", "2,4", "--first"]


def parse_job(job):
    """(音色, 対, 回数, 候補の並び)"""
    m = re.fullmatch(r"(\d+):(S|L|\d+@[\d.]+):(\d+):(.+)", job)
    if not m:
        raise SystemExit(f"{job}: the form is PATCH:PAIR:TURNS:CANDIDATE;CANDIDATE;...")
    cands = m[4].split(";")
    for c in cands:
        if c not in ("null", "now"):
            change(c)
    return int(m[1]), m[2], int(m[3]), cands


def change(cand):
    """候補の、替える欄"""
    out = {}
    for q in cand.split(",") if cand not in ("null", "now") else ():
        name, _, v = q.partition("=")
        if name not in op.FIELDS or not v.isdigit() or int(v) >= op.size(name):
            raise SystemExit(f"{cand}: not a field and its value")
        out[name] = int(v)
    return out


def read(rec, k, kind, workers):
    """録音の (点, 画面に出す文)"""
    if kind in CONDITIONS:
        meta = json.loads(rec.with_suffix(".notes.json").read_text(encoding="utf-8"))
        patch = p.Patch(meta["voices"][str(k)], k, p.load(rec, kind, meta["plan"]), kind, mh.PAIR_GAIN, workers)
        over = p.excess(patch.now)
        places = int((over > p.OVER_DB[kind]).sum())
        return float(over.max()), f"max {over.max():+5.1f} dB, {places} places over the line; by block " + " ".join(f"{b}:{v:+.0f}" for b, v in zip(patch.blocks, over.max(axis=1)))
    takes, _, length, _ = pe.takes_of([str(rec)], [k])
    cells = {}
    for (_, b), pairs in sorted(takes.items()):
        diff, noise, _, n = sd.compare(pairs, length)
        cells[b] = float((diff - noise).mean())
    return float(np.mean(list(cells.values()))), "mean over the noise " + " ".join(f"block {b}: {v:+5.1f} dB" for b, v in cells.items())


def turns(job, values, folder, port, device, workers, log=print):
    """{候補: [回ごとの点]}"""
    k, kind, count, cands = job
    points = {c: [] for c in cands}
    log(f"patch {k} {kind}")
    for turn in range(1, count + 1):
        for c in cands:
            stem = f"{k}_{kind}_{re.sub(r'[=,]', '_', c)}_{turn}"
            used = folder / f"{stem}.json"
            ri.write(used, {str(k): dict(values[str(k)], **change(c))})
            rec = folder / f"{stem}.wav"
            p.main(["record", "--values", str(used), "--patch", str(k), "--port", port, "--device", device, "--out", str(rec),
                    *(CONDITIONS[kind] if kind in CONDITIONS else [*SWITCHED, kind]), *(["--null"] if c == "null" else [])])
            point, text = read(rec, k, kind, workers)
            points[c].append(point)
            log(f"  {turn} {c:14s} {text}")
    for c, v in points.items():
        log(f"  {c:16s} {min(v):+5.1f} .. {max(v):+5.1f} dB in {len(v)} turns")
    return points


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="対の比べを、対照と候補で交互に録って並べる")
    ap.add_argument("values")
    ap.add_argument("jobs", nargs="+", metavar="JOB")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    jobs = [parse_job(j) for j in args.jobs]
    values = json.loads(Path(args.values).read_text(encoding="utf-8"))
    folder = Path(args.dir)
    folder.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        turns(job, values, folder, args.port, args.device, args.workers, lambda t: print(t, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
