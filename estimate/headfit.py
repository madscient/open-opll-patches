"""実チップの音の頭を、模型のユーザー音色と波形で比べて値を決める。相手は内蔵の旋律音色か、リズムの BD。

    py estimate/headfit.py record --port P --device N --out ROM.wav --patches 1,4 [--blocks 1,2,3,4,5,6] [--notes 10] [--hold 0.1]
    py estimate/headfit.py table  --rec ROM.wav --patch 4 --values VALUES.json [--at FIELD=V,...] [--repeat 10]
    py estimate/headfit.py grid   --rec ... --grid "FIELD=RANGE ..." [--grid ...]
    py estimate/headfit.py search --rec ... [--set FIELD=V,...] [--count 9000] [--limit 75] [--json OUT]

--patch を書かなければ、analysis/rhythmavg.py record の録音の BD を読む。BD は ch6 のふつうの 2 演算子の FM なので、旋律のユーザー音色として描ける。
table は 1 欄ずつ全部の値を試す。grid は格子の総当たり。search は乱数で広く撒いてから、良い順に 1 欄と 2 欄を動かして登る。
点は、ブロックごとの差（dB。録音の音のうち最も近いものとの差を、キーオンの位置を変えた --repeat 回の中央値で）の平均。
模型に内蔵音色は描かせない。
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for d in (HERE, ROOT / "analysis", ROOT / "harness"):
    sys.path.insert(0, str(d))
import headhit as hh  # noqa: E402
import modelhead as mh  # noqa: E402
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import rhythmavg as ra  # noqa: E402
import voicefit as vf  # noqa: E402

GAIN = mh.PAIR_GAIN     # 模型に対する旋律の大きさ（COUPLING つき。coupling.py で測る）。BD は −2 倍（リズムの出口は旋律の 2 倍で、向きが逆）
KILL_ON, KILL_OFF, SETUP, KEY = 0.005, 0.035, 0.06, 0.12      # 内蔵音色の 1 音の枠の頭から（秒）
SPAN = {"M.ML": (0, 1, 2, 3), "C.ML": (0, 1, 2), "M.KSL": range(4), "C.KSL": range(4), "M.TL": range(64), "M.FB": range(8), "M.DM": (0, 1), "C.DC": (0, 1),
        "M.AR": range(16), "M.DR": range(16), "M.SL": range(16), "M.RR": range(16), "M.EG": (0, 1), "M.KR": (0, 1),
        "C.AR": range(16), "C.DR": range(16), "C.SL": range(16), "C.RR": range(16), "C.EG": (0, 1), "C.KR": (0, 1)}
# search が撒く範囲（頭に効く欄だけ。ここに無い欄は --set か 0）
SOW = {"C.AR": range(10, 16), "M.AR": range(8, 16), "M.DR": range(6, 16), "M.SL": range(16), "M.RR": range(2, 16), "M.TL": range(0, 48), "M.FB": range(8),
       "M.ML": (0, 1, 2, 3), "M.KR": (0, 1), "M.DM": (0, 1), "C.DC": (0, 1), "M.EG": (0, 1), "M.KSL": range(4)}


def key(m):
    return tuple(sorted(m.items()))


def rom_song(patches, blocks, notes, hold):
    """内蔵音色を ch0 で、KILL の音を挟みながら鳴らす。(曲, [(番号, ブロック, 予定のキーオン)])"""
    ticks = int(np.ceil((KEY + hold + 0.10) * mf.RATE / vf.EG_TICK))
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00)] + [(0, i, v) for i, v in enumerate(op.encode(vf.KILL))]
    plan = []
    for k, b in [(k, b) for _ in range(notes) for k in patches for b in blocks]:
        key = (b << 1) | (mf.FNUM >> 8)
        t = mf.HW_LEAD + len(plan) * ticks * vf.EG_TICK / mf.RATE
        at = lambda s: round((t + s) * mf.R)     # noqa: E731,B023
        ev += [(at(0), 0x30, 0x0F), (at(0), 0x10, mf.FNUM & 0xFF), (at(0), 0x20, key), (at(KILL_ON), 0x20, 0x10 | key), (at(KILL_OFF), 0x20, key)]
        ev += [(at(SETUP), 0x30, k << 4), (at(KEY), 0x20, 0x10 | key), (at(KEY + hold), 0x20, key)]
        plan.append((k, b, at(KEY) / mf.R))
    end = plan[-1][2] + hold + 0.2
    return mf.write_events(ev + [(round(end * mf.R), 0x0F, 0x00)], end), plan


def rom_notes(rec, patch):
    """record の録音から、番号 patch の音を {ブロック: 音 × 標本}（キーオンの 10ms 前から）で"""
    wav = Path(rec)
    plan = json.loads(wav.with_suffix(".notes.json").read_text(encoding="utf-8"))
    late = wav.with_suffix(".late.json")
    if late.exists():
        bad = np.array([t for t, ms in json.loads(late.read_text(encoding="utf-8")) if ms > vf.LATE_KEY] or [-1.0])
        plan = [p for p in plan if np.abs(bad - p[2]).min() > 1e-3]
    rate, x = mh.RATE, mh.read_chip(wav)
    total = np.concatenate([[0.0], np.cumsum(vf.highpass(x, rate) ** 2)])
    T = np.array([t for _, _, t in plan])

    def g(q):
        return total[((T + q) * rate).astype(int)]
    # 音色が混ざっているので、増えた量でなく、直前の無音に対する比で決める。量で決めると、頭の大きい音色の、頭の少し後ろに合う
    s = max(mf.shift_range(wav), key=lambda q: np.median(np.log(g(q + 0.003) - g(q) + 1e-9) - np.log(g(q) - g(q - 0.003) + 1e-9)))
    out = {}
    for k, b, t in plan:
        if k == patch:
            i = int(round((t + s - 0.010) * rate))
            out.setdefault(b, []).append(x[i:i + int(0.11 * rate)])
    return {b: np.array(v) for b, v in out.items()}, rate, 0.010


class Score:
    def __init__(self, recs, blocks, window, patch=None, slow=0.0, workers=4):
        self.targets, self.window, self.slow, self.workers = [], window, slow, workers
        found = {}
        for rec in recs:
            if patch is None:
                segs, rate, _, before, _, _ = ra.cut_notes(rec, band=(2, 20000))
                notes = {b: s if rate == mh.RATE else mh.resample(s, rate) for (p, b), s in segs.items() if p == "BD"}
                rate = mh.RATE
            else:
                notes, rate, before = rom_notes(rec, patch)
            a, n = int((before - 0.004 - max(-window[0], 0) / 1000) * rate), int((window[1] / 1000 + 0.012 + slow) * rate)
            for b, s in notes.items():
                found.setdefault(b, []).append(s[:, a:a + n])
        for b in blocks or sorted(found):
            if b not in found:
                raise SystemExit(f"no notes at block {b}")
            self.targets.append((b, np.concatenate(found[b])))

    def points(self, moves, base, repeat, seed=1):
        out = np.zeros((len(moves), len(self.targets)))
        for i, (b, heads) in enumerate(self.targets):
            res = mh.search([m for m in moves for _ in range(repeat)], base, b, heads, self.window, head=max(0.008, self.window[1] / 1000 + 0.0035) + self.slow,
                            workers=self.workers, seed=seed + b)
            out[:, i] = np.median(np.array([r[0] for r in res]).reshape(len(moves), repeat), axis=1)
        return out


def search(score, base, sow, count, limit, seed):
    t = time.time()
    rng = np.random.default_rng(seed)
    table = {}

    def rate(ms, n):
        ms = [m for m in {key(m): m for m in ms}.values() if table.get(key(m), (0, 0))[1] < n]
        if ms:
            for m, p in zip(ms, score.points(ms, base, n, len(table) * 7 + n)):
                table[key(m)] = (float(p.mean()), n, p)
    rate([{k: int(rng.choice(list(v))) for k, v in sow.items()} for _ in range(count)], 1)
    top = sorted(table, key=lambda k: table[k][0])
    print(f"({time.time() - t:.0f} s) {len(top)} random voices, best {table[top[0]][0]:.1f} dB", flush=True)
    rate([dict(k) for k in top[:150]], 5)
    done = set()
    while time.time() - t < limit:
        best = [k for k in sorted(table, key=lambda k: table[k][0]) if table[k][1] >= 5]
        cur = [k for k in best[:40] if k not in done][:3]
        if not cur:
            break
        trial = []
        for k in cur:
            done.add(k)
            m = dict(k)
            mv = [(f, u) for f, v in sow.items() for u in v if u != m[f] and (len(v) <= 4 or abs(u - m[f]) <= (4 if f == "M.TL" else 2))]
            trial += [dict(m, **{a: b}) for a, b in mv]
            pairs = [(x, y) for x, y in itertools.combinations(mv, 2) if x[0] != y[0]]
            for i in rng.choice(len(pairs), min(len(pairs), 500), replace=False):
                (a, b), (c, d) = pairs[i]
                trial.append(dict(m, **{a: b, c: d}))
        rate(trial, 1)
        rate([dict(k) for k in sorted(table, key=lambda k: table[k][0])[:50]], 5)
        b = min((k for k in table if table[k][1] >= 5), key=lambda k: table[k][0])
        print(f"({time.time() - t:.0f} s, {len(table)} voices) {table[b][0]:.1f} dB {np.round(table[b][2], 1)}", flush=True)
    return [(table[k][0], table[k][2], dict(k)) for k in sorted(table, key=lambda k: table[k][0]) if table[k][1] >= 5]


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="内蔵音色かリズムの BD の頭を、模型のユーザー音色と波形で比べて値を決める")
    ap.add_argument("cmd", choices=["record", "search", "table", "grid"])
    ap.add_argument("--port")
    ap.add_argument("--device")
    ap.add_argument("--out")
    ap.add_argument("--patches", default="", help="record で鳴らす番号")
    ap.add_argument("--notes", type=int, default=10, help="record の、番号とブロックの組ごとの音の数")
    ap.add_argument("--hold", type=float, default=0.1)
    ap.add_argument("--rec", nargs="+")
    ap.add_argument("--patch", type=int, help="読む内蔵音色の番号。書かなければリズムの BD")
    ap.add_argument("--values", help="table・grid・search の基にする値の JSON（--patch の番号の値）")
    ap.add_argument("--blocks", help="既定は録音にある全部（record では 1,2,3,4,5,6）")
    ap.add_argument("--window", default="0-5", help="比べる区間（立ち上がり＝山の 35%% からの ms）。前も比べるときは --window=-5:12 の形")
    ap.add_argument("--slow", type=float, default=0.0, help="立ち上がりがキーオンから何秒まで遅れてよいか。その分だけ長く描く")
    ap.add_argument("--set", default="", help="全部の候補に共通の値（書かない欄は --values の値か 0）")
    ap.add_argument("--at", default="", help="table・grid の基の値")
    ap.add_argument("--grid", action="append", default=[])
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--keep", type=int, default=100, help="grid で、1 回ずつ描いた後に --repeat 回描き直す数")
    ap.add_argument("--count", type=int, default=9000)
    ap.add_argument("--limit", type=float, default=75, help="search の秒数")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gain", type=float, help="模型に対する録音の大きさ。既定は旋律 GAIN、BD はその −2 倍")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shown", type=int, default=12)
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    blocks = [int(b) for b in args.blocks.split(",")] if args.blocks else None
    if args.cmd == "record":
        sg, plan = rom_song([int(k) for k in args.patches.split(",")], blocks or [1, 2, 3, 4, 5, 6], args.notes, args.hold)
        wav = Path(args.out)
        wav.with_suffix(".notes.json").write_text(json.dumps(plan), encoding="utf-8")
        mf.record_if_needed(sg, wav, args.port, args.device)
        print(f"{wav}: {len(plan)} notes, {sg.time / mf.R:.0f} s")
        return 0
    mh.GAIN = args.gain if args.gain is not None else GAIN if args.patch else -2 * GAIN
    mh.BAND = (0.0, 9000.0)

    def fields(t):
        return {n: int(v) for n, v in (p.split("=") for p in t.split(",") if p)}
    base = {n: 0 for n in op.FIELDS}
    if args.values:
        base.update(vf.base_voice(json.loads(Path(args.values).read_text(encoding="utf-8")), args.patch))
    base.update(fields(args.set))
    at = fields(args.at)
    if all(mf.from_model(r) for r in args.rec):
        mh.COUPLING = ()                       # 模型の描画は録音の経路を通っていない
    score = Score(args.rec, blocks, tuple(float(v) for v in args.window.split(":" if ":" in args.window else "-")), patch=args.patch, slow=args.slow,
                  workers=args.workers)
    blocks = [b for b, _ in score.targets]
    if args.cmd == "table":
        base.update(at)
        rows = [(f, v) for f, r in SPAN.items() for v in r if f != "M.TL" or abs(v - base[f]) <= 6]
        p = score.points([{f: v} for f, v in rows], base, args.repeat).mean(axis=1)
        for f in SPAN:
            print(f"  {f:5s} " + "  ".join(("*" if base[f] == v else "") + f"{v}:{q:.1f}" for (g, v), q in zip(rows, p) if g == f))
        return 0
    if args.cmd == "search":
        res = search(score, base, {f: v for f, v in SOW.items() if f not in fields(args.set)}, args.count, args.limit, args.seed)
    else:
        base.update(at)
        moves = [dict(q) for q in dict.fromkeys(key(m) for g in args.grid for m in hh.grid(g))]
        p = score.points(moves, base, 1)
        moves = [moves[i] for i in np.argsort(p.mean(axis=1))[:args.keep]]
        p = score.points(moves, base, args.repeat, seed=11)
        res = [(float(p[i].mean()), p[i], moves[i]) for i in np.argsort(p.mean(axis=1))]
    print(f"mean over the blocks {blocks} [dB], each block, the voice")
    for m, p, v in res[:args.shown]:
        print(f"  {m:6.1f}  " + " ".join(f"{q:6.1f}" for q in p) + "  " + " ".join(f"{a}={b}" for a, b in v.items()))
    if args.json:
        Path(args.json).write_text(json.dumps([[v, m, list(map(float, p))] for m, p, v in res[:400]]), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
