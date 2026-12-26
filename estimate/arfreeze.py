"""キャリアの速い AR を、アタックの途中で「止める探り音色」に替えた音の大きさで読む。

    py estimate/arfreeze.py truth --ars 9,...,15 --ksrs 0,1 --engine DLL [--seed S] [--json OUT]                                    # 模型
    py estimate/arfreeze.py truth --ars 9,...,15 --ksrs 0,1 --engine DLL --port MSXGCA:COMn --device N --out REC.wav [--seed S] [--json OUT]
    py estimate/arfreeze.py rom --patches 2,3,... --engine DLL --port MSXGCA:COMn --device N --out REC.wav [--json OUT]
    py estimate/arfreeze.py fit --ref A.json[,B.json] --target C.json [--ksr-of 13:1]

キーオン、空の書き込み n 個（チャンネル 8 の F-Num の下位）、探り音色への切り替えを、曲の同じ時刻に続けて書く。アタックの途中で AR 15 に
替えるとエンベロープはその大きさで止まるので、止まった大きさと探り音色を新しく鳴らした音の差（dB）が、キーオンから替えるまでの
間のアタックの進みになる。間の長さは台の書き込みの速さで決まり、MGA の経路だけで読める。SPFM Light の台は間がミリ秒の単位で揺れる。
MGA のプラグインは、書き込みのたびに送り手を起こし、溜まった分を 1 つの束にして送る。束の中は MGA が µs の待ちで刻むが、束と束の間には
USB の往復が入る。キーオンの前に空の書き込みを --filler 個置くと、送り手の領域が埋まってキーオンから替えるまでが 1 つの束に入り、
間が書き込みの数だけで決まる（置かないと、同じ n でも束の切れ方で値が 2 つの塊に分かれた）。
答えの分かる音色（truth）はユーザー音色で、キャリアの AR と KSR だけを変え、替えるのは 05h（C.AR 15）の書き込み 1 個。内蔵音色（rom）は
30h の書き込み 1 個でユーザー音色の探り音色に替える。fit は、同じ n の差の並びを truth の AR ごとの並びと比べる。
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
NS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32]
REPEAT = 3
FILLER = 50
HOLD = 0.3
GAP = 0.2
WIN = (0.08, 0.27)   # 大きさを測る区間（キーオンの予定から秒）
DUMMY_REG = 0x18
SILENT = 60.0        # これより深い差は、替えた時点でアタックの最初の段がまだ来ていない
ON_DB = 20
CAP = 45.0
FIT_NS = NS
FIT_TOL = 3.0
FIT_MARGIN = 1.5
PROBE = dict(mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63, "C.SL": 0, "C.DR": 0, "C.AR": 15})


def probe_voice(mult=1):
    return dict(PROBE, **{"C.ML": mult, "M.ML": mult})


def truth_voice(ar, ksr, mult=1):
    return dict(probe_voice(mult), **{"C.AR": ar, "C.KR": ksr})


def probe_freq(block, fnum, mult):
    return fnum * 3579545 / 72 / 2 ** (19 - block) * mf.RATIO[mult]


def song(voices, repeat=REPEAT, filler=FILLER, block=mf.BLOCK, fnum=mf.FNUM, mult=1):
    """voices は dict（ユーザー音色。05h で C.AR 15 に替える）か int（内蔵音色。30h で探り音色に替える）。音色ごとに REPEAT 回、NS の各 n と
    探り音色だけの音（n = None）を鳴らす（音量 0、TEST の b1 を立てる）。mult は探り音色の MULT。(曲, [(音色の順, n, 予定の頭の秒)])"""
    key = (block << 1) | (fnum >> 8)
    probe = op.encode(probe_voice(mult))
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, fnum & 0xFF), (0, 0x20, key)]
    t = mf.HW_LEAD
    plan = []
    for i, v in enumerate(voices):
        for _ in range(repeat):
            # 探り音色だけの音を先に置く。曲の最初の音が大きいので、録音の最初の音の頭で時刻のずれが決まる
            for n in [None] + NS:
                pre, at = round((t - 0.1) * R), round(t * R)
                # キーオンの前の空の書き込み。MGA の送り手の領域を埋め、キーオンから替えるまでを 1 つの束に入れる
                ev += [(at, DUMMY_REG, 0x00)] * filler
                if n is None:
                    ev += [(pre, j, val) for j, val in enumerate(probe)] + [(pre, 0x30, 0x00), (at, 0x20, 0x10 | key)]
                elif isinstance(v, dict):
                    ev += [(pre, j, val) for j, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00), (at, 0x20, 0x10 | key)]
                    ev += [(at, DUMMY_REG, 0x00)] * n + [(at, 0x05, probe[5])]
                else:
                    ev += [(pre, j, val) for j, val in enumerate(probe)] + [(pre, 0x30, v << 4), (at, 0x20, 0x10 | key)]
                    ev += [(at, DUMMY_REG, 0x00)] * n + [(at, 0x30, 0x00)]
                ev.append((round((t + HOLD) * R), 0x20, key))
                plan.append((i, n, t))
                t += HOLD + GAP
    ev.append((round(t * R), 0x0F, 0x00))
    return mf.write_events(ev, t), plan


def tone_db(x, rate, f, a, b):
    """x[a:b] の周波数 f の成分の大きさ（dB）。MGA の 4.27kHz の線と低い所の雑音を入れないため、f の正弦波を最小二乗で当てる"""
    seg = x[a:b]
    tt = np.arange(len(seg)) / rate
    A = np.stack([np.cos(2 * np.pi * f * tt), np.sin(2 * np.pi * f * tt), np.ones_like(tt)], 1)
    coef, *_ = np.linalg.lstsq(A, seg, rcond=None)
    return float(20 * np.log10(np.hypot(coef[0], coef[1]) + 1e-12))


def pitch(x, rate, a, b, f0):
    seg = x[a:b]
    tt = np.arange(len(seg)) / rate
    fs = np.arange(f0 * 0.98, f0 * 1.02, 0.01)
    return float(fs[np.argmax([abs(np.sum(seg * np.exp(-2j * np.pi * q * tt))) for q in fs])])


def onsets(x, rate):
    """1ms ごとの大きさが、下から 10% の床より ON_DB 上に出た時刻（秒）の並び"""
    w = max(1, int(0.001 * rate))
    k = len(x) // w
    level = 20 * np.log10(np.sqrt(np.mean(x[:k * w].reshape(k, w) ** 2, axis=1)) + 1e-12)
    on = level > np.percentile(level, 10) + ON_DB
    return np.flatnonzero(on[1:] & ~on[:-1]) * w / rate + w / rate, on, w


def analyze(x, rate, plan, nvoices, f0):
    """音色ごとに {n: [差 dB, ...]}。録音と曲の時刻のずれは、録音の最初の音の頭（曲の最初の音は探り音色だけの音）で決める。
    hw_notes_at の当てはめは、同じ長さの音が等間隔に並ぶこの曲では 1 音以上ずれた候補を選んだ（実チップで、ずれ 3.66 秒）"""
    heads, on, w = onsets(x, rate)
    # MGA の録音は頭の約 25ms に −25dBFS から下がる過渡がある。立ち上がりの縁だけを音の頭とするので、それは頭に数えない
    if on[:int(0.1 * rate / w)].all():
        raise SystemExit("the recording starts while a note is sounding")
    if not len(heads):
        raise SystemExit("no note found")
    shift = float(heads[0] - plan[0][2])
    # 確かめ: 探り音色だけの音の頭が、予定 + ずれの近くにあるか
    devs = []
    for _, n, t in plan:
        if n is None:
            near = heads[np.abs(heads - (t + shift)) < 0.05]
            devs.append(float(near[0] - t - shift) if len(near) else None)
    found = [d for d in devs if d is not None]
    print(f"shift {shift:.4f} s; reference notes found {len(found)}/{len(devs)}, onset spread "
          f"{min(found) * 1000:+.1f}..{max(found) * 1000:+.1f} ms", flush=True)
    i0, _, t0 = plan[0]
    f = pitch(x, rate, int((t0 + shift + WIN[0]) * rate), int((t0 + shift + WIN[1]) * rate), f0)
    print(f"probe pitch {f:.2f} Hz", flush=True)
    levels = [tone_db(x, rate, f, int((t + shift + WIN[0]) * rate), int((t + shift + WIN[1]) * rate)) for _, _, t in plan]
    out = []
    for i in range(nvoices):
        ref = float(np.median([lv for (j, n, _), lv in zip(plan, levels) if j == i and n is None]))
        drops = {n: [] for n in NS}
        for (j, n, _), lv in zip(plan, levels):
            if j == i and n is not None:
                drops[n].append(round(ref - lv, 2))
        out.append({"ref_db": round(ref, 2), "drops": drops})
    return out


def show(head, drops):
    cells = []
    for n in NS:
        vals = drops[n]
        cells.append("/".join("--" if v > SILENT else f"{v:.0f}" for v in vals))
    print(f"{head:22s} " + " ".join(f"{c:>10s}" for c in cells), flush=True)


def header():
    print(f"{'':22s} " + " ".join(f"{'n=' + str(n):>10s}" for n in NS), flush=True)


def run(args, voices, heads, meta):
    sg, plan = song(voices, args.repeat, args.filler, args.block, args.fnum, args.probe_mult)
    if args.out:
        wav = Path(args.out)
        mf.record_if_needed(sg, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
    else:
        rate, left, _ = vgm2wav.render(vgm.read(sg.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
        x = np.array(left, dtype=float)
    x = np.asarray(x, dtype=float)
    res = analyze(x - np.median(x), rate, plan, len(voices), probe_freq(args.block, args.fnum, args.probe_mult))
    header()
    for h, r in zip(heads, res):
        show(h, r["drops"])
    if args.json:
        rows = [dict(m, ref_db=r["ref_db"], drops={str(n): d for n, d in r["drops"].items()}) for m, r in zip(meta, res)]
        Path(args.json).write_text(json.dumps({"ns": NS, "block": args.block, "fnum": args.fnum, "probe_mult": args.probe_mult,
                                               "voices": rows}, indent=1), encoding="utf-8")


def medians(drops, ns):
    """n ごとの差の中央値。無音（SILENT より深い）は CAP に寄せる。中央値で、束の分かれ方の違う少数の音を外す"""
    return np.array([float(np.median(np.minimum(drops[str(n)], CAP))) for n in ns])


def pitch_of(doc):
    """録ったブロックと F-Num（KSR の効きがこれで決まる）。この 2 つを JSON に書く前の版はブロック 4・F-Num 290"""
    return doc.get("block", mf.BLOCK), doc.get("fnum", mf.FNUM)


def load_ref(paths):
    """truth の JSON を (AR, KSR) ごとにまとめる。({(AR, KSR): {"n": [差, ...]}}, (ブロック, F-Num))"""
    ref, where = {}, set()
    for p in paths:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        where.add(pitch_of(doc))
        for v in doc["voices"]:
            d = ref.setdefault((v["ar"], v["ksr"]), {})
            for n, vals in v["drops"].items():
                d.setdefault(n, []).extend(vals)
    if len(where) != 1:
        raise SystemExit(f"references were recorded at different (block, F-Num): {sorted(where)}")
    return ref, where.pop()


def classify(m, ref, ksr, ns):
    """的の中央値 m を、同じ KSR の物差しの AR ごとの中央値と比べる。(決めた AR の文字列か None, {AR: 隔たり}, 理由)。
    隔たりは n ごとの中央値の差の絶対値の平均（dB）"""
    dist = {ar: float(np.mean(np.abs(m - medians(d, ns)))) for (ar, k), d in ref.items() if k == ksr}
    if not dist:
        return None, dist, f"no reference with KSR {ksr}"
    order = sorted(dist, key=dist.get)
    best = dist[order[0]]
    if best > FIT_TOL:
        return None, dist, f"nearest AR {order[0]} is {best:.2f} dB away"
    near = sorted(ar for ar in dist if dist[ar] <= best + FIT_MARGIN)
    if near == [order[0]]:
        return str(near[0]), dist, f"{best:.2f} dB"
    return None, dist, f"ARs {near} are within {FIT_MARGIN} dB of the nearest"


def fit(args):
    ns = [int(v) for v in args.ns.split(",")]
    ref, where = load_ref(args.ref.split(","))
    ksr_of = dict((int(a), int(b)) for a, b in (kv.split(":") for kv in args.ksr_of.split(","))) if args.ksr_of else {}
    tally = {}
    doc = json.loads(Path(args.target).read_text(encoding="utf-8"))
    if pitch_of(doc) != where:
        raise SystemExit(f"the target was recorded at (block, F-Num) {pitch_of(doc)} but the references at {where}")
    for v in doc["voices"]:
        ksr = v["ksr"] if "ar" in v else ksr_of.get(v["patch"], 0)
        m = medians(v["drops"], ns)
        got, dist, why = classify(m, ref, ksr, ns)
        head = f"AR {v['ar']} KSR {ksr}" if "ar" in v else f"patch {v['patch']} (KSR {ksr})"
        ds = " ".join(f"{ar}:{d:.1f}" for ar, d in sorted(dist.items()))
        print(f"{head:20s} medians {' '.join(f'{x:4.1f}' for x in m)}  dist {ds}  -> {got} ({why})", flush=True)
        if "ar" in v:
            res = "undecided" if got is None else ("hit" if got == str(v["ar"]) else "MISS")
            tally[res] = tally.get(res, 0) + 1
    if tally:
        print(f"tally {tally}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="キャリアの速い AR を、止める探り音色に替えた音の大きさで読む")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("truth")
    tr.add_argument("--ars", default="9,10,11,12,13,14,15")
    tr.add_argument("--ksrs", default="0,1")
    tr.add_argument("--seed", help="音色の並びを乱数で混ぜる")
    rm = sub.add_parser("rom")
    rm.add_argument("--patches", required=True)
    for p in (tr, rm):
        p.add_argument("--engine", required=True)
        p.add_argument("--port")
        p.add_argument("--device")
        p.add_argument("--out")
        p.add_argument("--json")
        p.add_argument("--repeat", type=int, default=REPEAT)
        p.add_argument("--filler", type=int, default=FILLER)
        p.add_argument("--block", type=int, default=mf.BLOCK)
        p.add_argument("--fnum", type=int, default=mf.FNUM)
        p.add_argument("--probe-mult", type=int, default=1, help="探り音色の MULT のレジスタ値（低いブロックで音程を上げる）")
    ft = sub.add_parser("fit")
    ft.add_argument("--ref", required=True, help="truth の JSON（カンマで並べる）")
    ft.add_argument("--target", required=True)
    ft.add_argument("--ksr-of", default="", help="内蔵音色のキャリアの KSR（13:1 の形。書かない音色は 0）")
    ft.add_argument("--ns", default=",".join(str(n) for n in FIT_NS))
    args = ap.parse_args(argv)

    if args.cmd == "fit":
        fit(args)
        return 0

    if args.cmd == "truth":
        pairs = [(a, k) for k in (int(v) for v in args.ksrs.split(",")) for a in (int(v) for v in args.ars.split(","))]
        if args.seed:
            random.Random(f"arfreeze-{args.seed}").shuffle(pairs)
        voices = [truth_voice(a, k, args.probe_mult) for a, k in pairs]
        heads = [f"AR {a} KSR {k}" for a, k in pairs]
        meta = [{"ar": a, "ksr": k} for a, k in pairs]
    else:
        ks = [int(v) for v in args.patches.split(",")]
        voices = ks
        heads = [f"patch {k}" for k in ks]
        meta = [{"patch": k} for k in ks]
    run(args, voices, heads, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
