"""残った候補だけを並べ、1 候補あたりの音を増やして内蔵音色と比べる。

    py estimate/race.py --values V.json --patch K --voice FIELD=V,... [--voice FIELD=V,... ...] --port P --device N --out PREFIX
        [--set FIELD=V,...] [--blocks 1,2,3,4,6] [--repeat 12] [--rom-repeat 16] [--hold 0.15] [--takes 2] [--use-segments 0,1,2]
        [--reuse-only] [--json OUT]

--voice の 1 つが 1 つの候補（values の値から、書いた欄だけを替える）。voicefit の sweep は欄の組の総当たりしかできず、候補が多いと 1 候補の音が
2〜4 音になる。立ち上がりの形は音ごとに変わるので、その数では同じ候補の点が回ごとに 3dB ほど動いた（YM2413B の 11）。

判定は欄ごとに、その欄が効く区間だけで、その中で一番悪い区間の点で行う（field_segments・verdicts）。候補の点（--use-segments の区間の平均）だけで決めると、既定の 0〜2（頭の 0〜40ms）が
SL・RR の効く後ろの区間を数えず、頭の区間の書き込みの揺れで結論が変わった（YM2423 の 3 のキャリア。押す長さ 3 秒の回でも点は頭の 3 区間だけだった）。
同じ曲を --takes 回、別々に録り、頭の区間（40ms まで）の差は全部の回に出たときだけ数える（回の最小）。ほかの区間は回の平均。頭の揺れは回ごとに
外れる候補が変わるので、1 回だけの差は数えない（--takes 1 では頭の区間を判定に使わない）。
欄ごとに、その欄の値をとる候補の中に限界の内（ACCEPT）の候補があれば、その値は残る。全部の値が残れば「見分けられない」、効く区間に限界の取れた
区間が無ければ「比べられない」。候補の点の一覧（--use-segments）は、前と同じに出す。
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import modfit as mf  # noqa: E402
import voicefit as vf  # noqa: E402

HEAD_END = 0.04          # この時刻までに終わる区間を「頭」とする（AR と速い DR が効き、書き込みの揺れも出る）


def fields(text):
    return {n: int(v) for n, v in (p.split("=") for p in text.split(",") if p)}


def segment_kinds(segments, hold):
    """区間ごとの種類の集合。head: 40ms までに終わる、decay: 10ms から押している間、sustain: 40ms から押している間、release: 離した後"""
    kinds = []
    for a, b in segments:
        k = set()
        if b <= HEAD_END + 1e-9:
            k.add("head")
        if a >= 0.01 - 1e-9 and b <= hold + 1e-9:
            k.add("decay")
        if a >= HEAD_END - 1e-9 and b <= hold + 1e-9:
            k.add("sustain")
        if a >= hold - 1e-9:
            k.add("release")
        kinds.append(k)
    return kinds


# 欄ごとに効く区間の種類。AR は頭。DR は頭と減衰（速い DR は頭の中で済む）。SL は減衰と持続（減衰の速い演算子は 10〜40ms で SL に着く）。
# KSR と、エンベロープでない欄は全部の区間。RR と EGT は field_segments で EGT の値から決める
FIELD_KINDS = {"AR": {"head"}, "DR": {"head", "decay"}, "SL": {"decay", "sustain"}}


def field_kinds(name, cands=None):
    """欄の効く区間の種類（None は全部）。RR は、キャリアは EGT 1 なら離した後だけ（持続の段は止まる）、EGT 0 なら持続と離した後
    （離した後は速さ 7 だが、持続の段で RR が効く）。モジュレータは離すと止まるので、EGT 0 なら持続だけ、EGT 1 なら効く区間が無い。
    EGT は、キャリアは持続と離した後、モジュレータは持続だけ。候補の EGT が揃っていなければ、両方の場合の和"""
    op, f = name.split(".")
    if f in FIELD_KINDS:
        return FIELD_KINDS[f]
    if f == "EG":
        return {"sustain", "release"} if op == "C" else {"sustain"}
    if f == "RR":
        egs = {c.get(f"{op}.EG") for c in cands} if cands else {None}
        kinds = set()
        for eg in egs:
            if op == "C":
                kinds |= {"release"} if eg == 1 else {"sustain", "release"}
            elif eg != 1:
                kinds |= {"sustain"}
        return kinds
    return None


def field_segments(name, segments, hold, cands=None):
    want = field_kinds(name, cands)
    kinds = segment_kinds(segments, hold)
    return [i for i, k in enumerate(kinds) if want is None or (k & want)]


def combine_takes(excess, head):
    """excess: 回 × 候補 × 区間 の「点 − 限界」（比べられない区間は NaN）。頭の区間は回の最小（全部の回に出た差だけが残る。回が 1 つなら NaN）、
    ほかは回の平均"""
    e = np.asarray(excess, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # 全部の回で比べられない区間の平均は NaN のままでよい
        out = np.nanmean(e, axis=0) if e.shape[0] else e
    for s, h in enumerate(head):
        if h:
            col = e[:, :, s]
            out[:, s] = np.nan if e.shape[0] < 2 else np.where(np.isnan(col).any(axis=0), np.nan, col.min(axis=0))
    return out


def verdicts(cands, per_block, segments, hold, accept):
    """cands: 候補ごとの欄の値の辞書。per_block: {ブロック: 候補 × 区間 の combine_takes の結果}。候補の間で違う欄ごとに、
    {"field", "segments", "scores": 候補ごとの、効く区間の中で一番悪い区間の、一番悪いブロックの点, "kept", "rejected", "state"}。
    効く区間の平均を取ると、差が一部の区間にしか出ない欄（ゆっくり下がる音の SL は、SL に着いた後の区間だけ）で差が薄まった（YM2423 の 3 のキャリアの
    SL 1 が、0.44〜1.72 秒で +4.5dB でも、10ms からの 5 区間の平均では +1.2dB）。頭の揺れは combine_takes が先に除くので、ここでは最大を取る"""
    names = sorted({n for c in cands for n in c if len({cc.get(n) for cc in cands}) > 1})
    out = []
    for n in names:
        segs = field_segments(n, segments, hold, cands)
        scores = []
        for ci in range(len(cands)):
            per = [np.nanmax(m[ci][segs]) for m in per_block.values() if segs and not np.isnan(m[ci][segs]).all()]
            scores.append(float(max(per)) if per else None)
        values = sorted({c[n] for c in cands})
        if all(s is None for s in scores):
            out.append({"field": n, "segments": segs, "scores": scores, "kept": values, "rejected": [], "state": "not comparable"})
            continue
        kept = [v for v in values if any(s is not None and s <= accept for c, s in zip(cands, scores) if c[n] == v)]
        state = "no value fits" if not kept else ("not distinguished" if len(kept) == len(values) else "decided")
        out.append({"field": n, "segments": segs, "scores": scores, "kept": kept, "rejected": [v for v in values if v not in kept], "state": state})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="残った候補を、音を増やして比べる")
    ap.add_argument("--values", required=True)
    ap.add_argument("--patch", type=int, required=True)
    ap.add_argument("--voice", action="append", required=True, metavar="FIELD=V,...")
    ap.add_argument("--set", default="", metavar="FIELD=V,...")
    ap.add_argument("--port", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="1,2,3,4,6")
    ap.add_argument("--repeat", type=int, default=12)
    ap.add_argument("--rom-repeat", type=int, default=16)
    ap.add_argument("--hold", type=float, default=0.15)
    ap.add_argument("--takes", type=int, default=2, help="同じ曲を別々に録る回数（頭の区間の差は全部の回に出たときだけ数える）")
    ap.add_argument("--use-segments", default="0,1,2", help="候補の点の一覧に使う区間（判定には使わない）")
    ap.add_argument("--reuse-only", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    mf.REUSE_ONLY = args.reuse_only
    vf.set_hold(args.hold)
    vf.USE_SEGMENTS = [int(i) for i in args.use_segments.split(",")]
    base = dict(vf.base_voice(json.loads(Path(args.values).read_text(encoding="utf-8")), args.patch), **fields(args.set))
    voices = [dict(base, **fields(v)) for v in args.voice]
    points = {v: {} for v in args.voice}
    excess = {}                       # ブロック → 回ごとの 候補 × 区間
    segments = list(vf.SEGMENTS)
    for b in (int(b) for b in args.blocks.split(",")):
        for t in range(args.takes):
            name = f"{args.out}_b{b}.wav" if t == 0 else f"{args.out}_b{b}_t{t + 1}.wav"
            print(f"patch {args.patch}; {args.port}; block {b}" + (f"; take {t + 1}" if args.takes > 1 else ""), flush=True)
            mean, line, _ = vf.measure(args.patch, voices, args.port, args.device, name, [b], args.repeat, args.rom_repeat,
                                       lambda s: print(s, flush=True))
            if mean is None:
                continue
            segments = line.segments
            lim, vals = line.per[vf.block_label(b)]
            excess.setdefault(b, []).append(np.maximum(np.asarray(vals) - lim, vf.BELOW))
            if t == 0:
                for i, v in enumerate(args.voice):
                    points[v][b] = float(mean[i])
            for i, v in enumerate(args.voice):
                print(f"    {v}: {line(i)}", flush=True)
    print(f"candidate: worst block, mean; per block [dB from the limit, segments {args.use_segments}, take 1]")
    for v, p in sorted(points.items(), key=lambda q: max(q[1].values(), default=float("inf"))):
        if p:
            print(f"  {v}: {max(p.values()):+.1f}, {sum(p.values()) / len(p):+.1f}; " + " ".join(f"b{b} {o:+.1f}" for b, o in p.items()))
    head = ["head" in k for k in segment_kinds(segments, args.hold)]
    # 回が欠けたブロックは、頭の区間を判定に使えない（combine_takes が回の数で決める）
    per_block = {b: combine_takes(e, head) for b, e in excess.items()}
    cands = [fields(v) for v in args.voice]
    cands = [dict({n: base[n] for c in cands for n in c}, **c) for c in cands]
    for c in cands:                   # RR の効く区間は EGT で決まるので、--voice に書いていない EGT は values の値を入れる
        for op in ("C", "M"):
            c.setdefault(f"{op}.EG", base[f"{op}.EG"])
    accept = vf.ACCEPT[vf.is_model(args.port)]
    result = verdicts(cands, per_block, segments, args.hold, accept)
    print(f"by field, on the segments the field acts on (head segments only when all {args.takes} takes agree; within {accept:+.1f} dB is kept):")
    for r in result:
        sc = ", ".join(f"{v} {s:+.1f}" if s is not None else f"{v} -" for v, s in zip(args.voice, r["scores"]))
        print(f"  {r['field']}: {r['state']}; kept {r['kept']}" + (f", rejected {r['rejected']}" if r["rejected"] else "")
              + f"  [segments {r['segments']}: {sc}]")
    if args.json:
        Path(args.json).write_text(json.dumps({
            "patch": args.patch, "points": points, "takes": args.takes, "segments": [list(s) for s in segments],
            "excess": {str(b): [np.where(np.isnan(e), None, e).tolist() for e in es] for b, es in excess.items()},
            "verdicts": result}, indent=1, default=lambda o: None if isinstance(o, float) and np.isnan(o) else o), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
