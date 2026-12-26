"""今の値から欄を 1 つずつ全範囲で替えた写しを並べ、内蔵音色と比べて、外れている欄を探す。

    py estimate/widescan.py --values V.json --patch K --port P --device N --out REC.wav [--fields M.ML,C.KSL,...] [--set FIELD=V,...]
        [--blocks 2,4] [--hold 1.0] [--repeat 1] [--json OUT]

voicefit の fit は、決まっていない欄だけを振る。前の読み方で決めた欄のどれかが外れていると、どの組も合わずに止まる（YM2413B の 3・7・10・12・14。
VRC7 の 6 は、途中の表の M.SL が外れていた）。1 段ずらす check では、大きく外れた欄には届かない。ここでは、--fields の欄（省くと LFO の欄を除く全部）の
それぞれについて、今の値以外の全部の値を 1 つずつ入れた写しを作り、今の値の写しと一緒に 1 本の曲で鳴らす（組にはしない）。欄ごとに最も近い値と、
今の値からの点の差を出す。比べ方は voicefit と同じ（measure）。
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import voicefit as vf  # noqa: E402
import opllpatch as op  # noqa: E402
import modfit as mf  # noqa: E402


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="欄を 1 つずつ全範囲で替えて、外れている欄を探す")
    ap.add_argument("--values", required=True)
    ap.add_argument("--patch", type=int, required=True)
    ap.add_argument("--set", action="append", default=[], metavar="FIELD=V")
    ap.add_argument("--fields", help="振る欄（, で並べる）。省くと LFO の欄を除く全部")
    ap.add_argument("--port", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="2,4")
    ap.add_argument("--hold", type=float, default=1.0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--rom-repeat", type=int, default=12)
    ap.add_argument("--reuse-only", action="store_true", help="録ってある録音を読み直すだけ。使い回せなければ録らずに止まる")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    mf.REUSE_ONLY = args.reuse_only
    vf.set_hold(args.hold)
    values = json.loads(Path(args.values).read_text(encoding="utf-8"))
    k = args.patch
    sets = {n: int(v) for n, v in (p.split("=") for s_ in args.set for p in s_.split(","))}
    voice = dict(vf.base_voice(values, k), **sets)
    fields = args.fields.split(",") if args.fields else [n for n in op.FIELDS if n not in vf.UNSEEN]
    moves = [(None, None)] + [(n, u) for n in fields for u in range(op.size(n)) if u != voice[n]]
    voices = [voice if n is None else dict(voice, **{n: u}) for n, u in moves] + [voice, voice]
    blocks = [tuple(int(v) for v in b.split(":")) if ":" in b else int(b) for b in args.blocks.split(",")]

    def log(t):
        print(t, flush=True)

    log(f"patch {k}; {args.port}; {len(voices)} voices over {len(fields)} fields")
    mean, line, limit = vf.measure(k, voices, args.port, args.device, args.out, blocks, args.repeat, args.rom_repeat, log)
    if mean is None:
        return 1
    import numpy as np
    own = float(np.median(line.points[[0, -2, -1]], axis=0).mean())
    log(f"  now {own:+.1f} dB; {line(0)}")
    rows = []
    for n in fields:
        cands = [(float(mean[i]), u) for i, (m, u) in enumerate(moves) if m == n]
        best, u = min(cands)
        rows.append((best - own, n, u, best))
    rows.sort()
    log("  per field: the best value and how much better than now (negative is better)")
    for d, n, u, best in rows:
        log(f"    {n:6s} {voice[n]:>2} -> {u:>2}: {d:+6.1f} dB (point {best:+.1f})" + ("   <-- better" if d < -vf.ACCEPT[vf.is_model(args.port)] else ""))
    if args.json:
        Path(args.json).write_text(json.dumps({"patch": k, "voice": voice, "now": own, "limit": limit,
                                               "moves": [[n, u, float(mean[i])] for i, (n, u) in enumerate(moves)]}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
