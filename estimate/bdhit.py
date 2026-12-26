"""リズムの BD と、旋律に戻したユーザー音色を、同じチャンネル（ch6）で交互に鳴らして波形を比べる。

    py estimate/bdhit.py --port P --device N --out PREFIX --set FIELD=V,... --grid "FIELD=RANGE ..." [--grid ...] [--voice FIELD=V,... ...]
        [--blocks 2,4,6] [--repeat 3] [--bd 40] [--windows 0-1.5,1.5-5,5-20,20-60] [--hold 0.1] [--reuse-only] [--json OUT]

BD は ch6 のふつうの 2 演算子の FM なので、同じ 8 バイトのユーザー音色を ch6 で旋律として鳴らせば、同じ波形になる。リズムの出口は旋律の 2 倍の大きさで向きが逆
なので、ユーザー音色の音を −2 倍して比べる。比べ方は headhit の --pairwise（最初の区間の波形どうしを組ごとに揃え、そのずれのまま各区間の差を出す）。
1 音ごとに、KILL の音で両方の演算子を底まで落としてから鳴らす。キーオンの間隔は voicefit と同じエンベロープの周期の整数倍。ブロックごとに 1 本の曲。
--set は全部の候補に共通の値（書かない欄は 0）、--grid と --voice が候補。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import headhit as hh  # noqa: E402
import modfit as mf  # noqa: E402
import voicefit as vf  # noqa: E402
import hwcheck  # noqa: E402
import opllpatch as op  # noqa: E402

CH = 6
SCALE = -2.0
LEAD = 0.01
KILL_ON, KILL_OFF, SETUP, KEY = 0.01, 0.05, 0.10, 0.16       # 1 音の枠の頭から（秒）


def song(voices, block, repeat, n_bd, hold):
    order = [j for _ in range(repeat) for j in range(len(voices))]
    step = max(1, -(-len(order) // n_bd))
    mixed = []
    for i, j in enumerate(order):
        if i % step == 0:
            mixed.append(-1)
        mixed.append(j)
    mixed += [-1] * max(1, n_bd - mixed.count(-1))
    ticks = int(np.ceil((KEY + hold + 0.12) * mf.RATE / vf.EG_TICK))
    fnum = mf.FNUM
    key = (block << 1) | (fnum >> 8)
    kill = op.encode(vf.KILL)
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x37, 0xFF), (0, 0x38, 0xFF)]
    plan = []
    for n, j in enumerate(mixed):
        on = round((mf.HW_LEAD + KEY + n * ticks * vf.EG_TICK / mf.RATE) * mf.R)
        at = lambda s: on + round((s - KEY) * mf.R)     # noqa: E731
        ev += [(at(0), 0x0E, 0x00)] + [(at(0), i, v) for i, v in enumerate(kill)]
        ev += [(at(0), 0x30 + CH, 0x0F), (at(0), 0x10 + CH, fnum & 0xFF), (at(0), 0x20 + CH, key)]
        ev += [(at(KILL_ON), 0x20 + CH, 0x10 | key), (at(KILL_OFF), 0x20 + CH, key)]
        regs = op.encode(voices[j if j >= 0 else 0])
        ev += [(at(SETUP), i, v) for i, v in enumerate(regs)] + [(at(SETUP), 0x30 + CH, 0x00), (at(SETUP), 0x0E, 0x20 if j < 0 else 0x00)]
        off = on + round(hold * mf.R)
        ev += [(on, 0x0E, 0x30), (off, 0x0E, 0x20)] if j < 0 else [(on, 0x20 + CH, 0x10 | key), (off, 0x20 + CH, key)]
        plan.append((j, block, on / mf.R))
    end = plan[-1][2] + hold + 0.2
    ev += [(round(end * mf.R), 0x0E, 0x00), (round(end * mf.R), 0x0F, 0x00)]
    return mf.write_events(ev, end), plan


def main(argv=None):
    ap = argparse.ArgumentParser(description="リズムの BD とユーザー音色を同じチャンネルで比べる")
    ap.add_argument("--port", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="")
    ap.add_argument("--grid", action="append", default=[])
    ap.add_argument("--voice", action="append", default=[])
    ap.add_argument("--blocks", default="2,4,6")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--bd", type=int, default=40)
    ap.add_argument("--windows", default="0-1.5,1.5-5,5-20,20-60")
    ap.add_argument("--hold", type=float, default=0.1)
    ap.add_argument("--shift", type=float, default=0.69)
    ap.add_argument("--shown", type=int, default=16)
    ap.add_argument("--reuse-only", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    mf.REUSE_ONLY = args.reuse_only

    def read(t):
        return {n: int(v) for n, v in (p.split("=") for p in t.split(",") if p)}
    base = dict({n: 0 for n in op.FIELDS}, **read(args.set))
    moves = [read(v) for v in args.voice]
    for g in args.grid:
        moves += [m for m in hh.grid(g) if m not in moves]
    voices = [dict(base, **m) for m in moves]
    windows = [tuple(float(v) for v in w.split("-")) for w in args.windows.split(",")]
    result = {}
    for b in (int(q) for q in args.blocks.split(",")):
        sg, plan = song(voices, b, args.repeat, args.bd, args.hold)
        wav = Path(f"{args.out}_b{b}.wav")
        mf.record_if_needed(sg, wav, args.port, args.device)
        late = wav.with_suffix(".late.json")
        if late.exists():
            bad = np.array([t for t, ms in json.loads(late.read_text(encoding="utf-8")) if ms > vf.LATE_KEY] or [-1.0])
            plan = [p for p in plan if np.abs(bad - p[2]).min() > 1e-3]
        rate, x = hwcheck.read_wav(str(wav))
        x = np.asarray(x, dtype=float)
        x = vf.highpass(x - np.median(x), rate)
        shift = hh.head_shift(x, rate, [t for _, _, t in plan], args.shift)
        span = LEAD + args.hold
        cuts = [(v, vf.cut(x, rate, t + shift - LEAD, span) * (1.0 if v < 0 else SCALE)) for v, _, t in plan]
        ref = [s for v, s in cuts if v < 0]
        # 音ごとに、高い成分の立ち上がりで粗く揃える（組ごとの細かいずれは PairMatch が取る）
        edge = int(0.003 * rate)
        taper = np.ones(len(ref[0]))
        taper[:edge], taper[-edge:] = np.linspace(0, 1, edge), np.linspace(1, 0, edge)

        def onset(s):
            X = np.fft.rfft(s * taper)
            X[np.fft.rfftfreq(len(s), 1 / rate) < hh.ONSET_HZ] = 0
            a = np.abs(np.fft.irfft(X, len(s)))
            return int(np.argmax(a > 0.25 * a.max()))
        zero = int(LEAD * rate)
        cuts = [(v, np.roll(s, zero - onset(s))) for v, s in cuts]
        refs = np.array([s for v, s in cuts if v < 0])
        sides = [(zero + int(a * rate / 1000), zero + int(c * rate / 1000)) for a, c in windows]
        pm = hh.PairMatch(refs, sides, rate)
        own = np.array([pm.near(r, i) for i, r in enumerate(refs)])
        rows = {}
        for v, s in cuts:
            if v >= 0:
                rows.setdefault(v, []).append(pm.near(s))
        score = {v: np.median(np.array(r), axis=0) for v, r in rows.items()}
        result[b] = {"own": list(map(float, np.median(own, axis=0))), "score": {v: list(map(float, s)) for v, s in score.items()}}
        print(f"block {b}: {len(refs)} BD notes, BD vs BD at {args.windows} ms: " + " ".join(f"{q:.1f}" for q in np.median(own, axis=0)), flush=True)
        for v in sorted(score, key=lambda k: score[k][0] + score[k][1])[:args.shown]:
            print(f"    {moves[v]}: " + " ".join(f"{q:6.1f}" for q in score[v]), flush=True)
    print("over the limit, mean over the first two windows; per block")
    both = [v for v in range(len(moves)) if all(v in r["score"] for r in result.values())]
    over = {v: [np.mean([r["score"][v][w] - r["own"][w] for w in (0, 1)]) for r in result.values()] for v in both}
    for v in sorted(both, key=lambda k: max(over[k]))[:args.shown]:
        print(f"  worst {max(over[v]):+5.1f}, mean {np.mean(over[v]):+5.1f}: " + " ".join(f"b{b} {o:+.1f}" for b, o in zip(result, over[v])) + f"  {moves[v]}")
    if args.json:
        Path(args.json).write_text(json.dumps({"moves": moves, "blocks": {str(b): r for b, r in result.items()}}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
