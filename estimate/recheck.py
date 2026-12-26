"""台や録音機を替えたときに、前の台で決めた値が今の台でも内蔵音色と合うかを短く確かめ直す。

    py estimate/recheck.py --values V.json --patches 5,9,... --port P --device N --out PREFIX [--blocks 4] [--repeat 6] [--reuse-only] [--json OUT]

音色ごとに 1 本の曲で、内蔵音色、values の値のユーザー音色、values から M.TL だけを 1 段ずらした音色を混ぜて鳴らし、voicefit の measure で比べる。
ずらした音色は、台の揺れや雑音で限界が緩み、違う音色まで合うようになっていないかの対照。values の値が合い、ずらした音色が合わなければ、その音色は
今の台でも前と同じに見分けられる。欄を 1 つずつ確かめるのは voicefit の check。
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import modfit as mf  # noqa: E402
import voicefit as vf  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="前の台で決めた値が今の台でも合うかを短く確かめ直す")
    ap.add_argument("--values", required=True)
    ap.add_argument("--patches", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="4")
    ap.add_argument("--repeat", type=int, default=6)
    ap.add_argument("--rom-repeat", type=int, default=8)
    ap.add_argument("--reuse-only", action="store_true", help="録ってある録音を読み直すだけ")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    mf.REUSE_ONLY = args.reuse_only
    values = json.loads(Path(args.values).read_text(encoding="utf-8"))
    accept = vf.ACCEPT[vf.is_model(args.port)]
    rows = []
    for k in (int(p) for p in args.patches.split(",")):
        own = vf.base_voice(values, k)
        tl = own["M.TL"]
        voices = [own, dict(own, **{"M.TL": tl + 1 if tl < 63 else tl - 1})]
        print(f"patch {k}; {args.port}", flush=True)
        mean, line, limit = vf.measure(k, voices, args.port, args.device, f"{args.out}_p{k}.wav", [int(b) for b in args.blocks.split(",")],
                                       args.repeat, args.rom_repeat, lambda t: print(t, flush=True))
        if mean is None:
            rows.append((k, None, None, limit))
            continue
        print(f"    the estimate {line(0)}\n    M.TL {tl} -> {voices[1]['M.TL']} {line(1)}", flush=True)
        rows.append((k, float(mean[0]), float(mean[1]), limit))
    print("patch: estimate / M.TL one step off [dB from the limit]")
    for k, a, b, _ in rows:
        print(f"  {k:2d}: " + ("cannot be compared" if a is None else
                               f"{a:+5.1f} / {b:+5.1f}  {'matches' if a <= accept else 'DOES NOT MATCH'}, "
                               f"{'told apart' if b > max(accept, a + accept) else 'NOT told apart from one step of M.TL'}"))
    if args.json:
        Path(args.json).write_text(json.dumps([dict(patch=k, own=a, decoy=b, limit=lim) for k, a, b, lim in rows], indent=1), encoding="utf-8")
    return 0 if all(a is not None and a <= accept for _, a, _, _ in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
