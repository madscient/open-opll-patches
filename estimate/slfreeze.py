"""内蔵音色のキャリアの SL を、押している途中で「止める探り音色」に替えた音の大きさで当てる。

    py estimate/slfreeze.py truth --seed S --truths 1,...,12 --engine DLL [--json OUT]                                   # 模型
    py estimate/slfreeze.py truth --seed S --truths 1,...,12 --engine DLL --port COMn --device N --out REC.wav [--json OUT]   # 実チップ
    py estimate/slfreeze.py rom --engine DLL --port COMn --device N --out REC.wav [--patches 1,...,15] [--json OUT]

音色を鳴らして TS 秒後に探り音色（キャリアは AR 15・DR 0・SL 0・EGT 1、モジュレータは TL 63）に替えると、キャリアのエンベロープは替えた時点の
減衰のまま止まり（SL 0 なので持続の段に移り、EGT 1 で下がらない）、音はほぼ正弦波になる。その大きさを、同じ探り音色を新しく鳴らした音
（減衰 0）と比べた差が、替えた時点のキャリアの減衰（dB）。持続の段にいて下がらない音色なら、どの TS でも SL × 3dB になる。キャリアの KSL は
替えた後は探り音色の値（0）になるので、差に入らない。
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
TS = [0.5, 1.0, 1.5]
AFTER = 0.4         # 替えてから離すまで
REF_HOLD = 0.6
GAP = 0.4
REPEAT = 2
WIN = (0.30, 0.05)  # 大きさを測る区間は、予定の離す時刻の WIN[0] 秒前から WIN[1] 秒前まで（鍵盤を押す書き込みは遅れることがあり、離す書き込みは予定どおり）
FLAT = 0.5          # TS をまたいだ差の幅（dB）がこれより大きければ、持続の段で下がっているとして SL を決めない
STEP_TOL = 0.75     # 差が SL × 3dB からこれより離れていれば決めない（1 段の 4 分の 1）
# 差がこれより深ければ決めない。深いほど差が SL × 3dB より大きく出る（実チップの正解で SL 5・6 は +0.2〜0.3dB、SL 10 は +1.1dB、SL 12 は +2.3dB で
# SL 13 に丸まった。模型も SL 8 で +0.45dB、SL 12 で +2.0dB）
MAX_DROP = 25.5
PROBE = dict(mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63, "C.SL": 0, "C.DR": 0, "C.AR": 15})


def sl_truth(seed, k):
    """確かめに使う乱数のユーザー音色。キャリアは EGT 1 で、DR 4〜12（1 秒より前に SL に着く）、SL 0〜12、KSL・KSR・AR 12〜15 も乱数。
    モジュレータは平らで値は乱数"""
    rng = random.Random(f"slfreeze-{seed}-{k}")
    return dict(mf.HOLD_BASE, **{"C.ML": rng.choice(mf.MULTS), "M.ML": rng.choice(mf.MULTS), "M.FB": rng.randrange(8),
                                 "M.DM": rng.randrange(2), "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 41),
                                 "C.AR": rng.randrange(12, 16), "C.DR": rng.randrange(4, 13), "C.SL": rng.randrange(0, 13),
                                 "C.KR": rng.randrange(2), "C.KSL": rng.randrange(4), "C.EG": 1, "C.RR": rng.randrange(16)})


def song(voices):
    """音色ごとに REPEAT 回、TS の各時刻で探り音色に替える音と、探り音色だけの音を鳴らす（ブロック 4・F-Num 290、音量 0、TEST の b1 を立てる）。
    voices が int（内蔵音色）なら 0x30 を 0 に書いてユーザー音色（探り音色）に、dict（ユーザー音色）なら探り音色の値を書いて替える。
    (曲, [(音色の番号, TS か None, 予定の頭の秒)]) を返す"""
    key = (mf.BLOCK << 1) | (mf.FNUM >> 8)
    probe = op.encode(PROBE)
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF), (0, 0x20, key)]
    t = mf.HW_LEAD
    plan = []
    for i, v in enumerate(voices):
        for _ in range(REPEAT):
            for ts in TS + [None]:
                pre = round((t - 0.1) * R)
                if ts is None:
                    ev += [(pre, j, val) for j, val in enumerate(probe)] + [(pre, 0x30, 0x00)]
                    hold = REF_HOLD
                elif isinstance(v, dict):
                    ev += [(pre, j, val) for j, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
                    ev += [(round((t + ts) * R), j, val) for j, val in enumerate(probe)]
                    hold = ts + AFTER
                else:
                    ev += [(pre, j, val) for j, val in enumerate(probe)] + [(pre, 0x30, v << 4), (round((t + ts) * R), 0x30, 0x00)]
                    hold = ts + AFTER
                ev += [(round(t * R), 0x20, 0x10 | key), (round((t + hold) * R), 0x20, key)]
                plan.append((i, ts, t))
                t += hold + GAP
    ev.append((round(t * R), 0x0F, 0x00))
    return mf.write_events(ev, t), plan


def rms_db(x, rate, t1):
    """離した時刻 t1 の WIN[0] 秒前から WIN[1] 秒前までの大きさ（dB）"""
    a, b = int((t1 - WIN[0]) * rate), int((t1 - WIN[1]) * rate)
    seg = x[a:b]
    return float(10 * np.log10(np.mean((seg - seg.mean()) ** 2) + 1e-24))


def decide(drops):
    """drops {TS: [差 dB, ...]} から SL。TS をまたいだ平均の幅が FLAT の内で、平均が SL × 3dB から STEP_TOL の内なら SL"""
    means = {ts: float(np.mean(v)) for ts, v in drops.items() if v}
    if len(means) < 2:
        return None, means, "too few notes"
    spread = max(means.values()) - min(means.values())
    if spread > FLAT:
        return None, means, f"not flat (spread {spread:.2f} dB)"
    m = float(np.mean(list(means.values())))
    if m > MAX_DROP:
        return None, means, f"mean {m:.2f} dB is too deep to read"
    sl = int(round(m / 3))
    if abs(m - 3 * sl) > STEP_TOL:
        return None, means, f"mean {m:.2f} dB is between SL steps"
    return sl, means, f"mean {m:.2f} dB"


def main(argv=None):
    ap = argparse.ArgumentParser(description="キャリアの SL を、止める探り音色に替えた音の大きさで当てる")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("truth")
    tr.add_argument("--seed", required=True)
    tr.add_argument("--truths", required=True)
    rm = sub.add_parser("rom")
    rm.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    for p in (tr, rm):
        p.add_argument("--engine", required=True)
        p.add_argument("--port")
        p.add_argument("--device")
        p.add_argument("--out")
        p.add_argument("--json")
    args = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    if args.cmd == "truth":
        ks = [int(v) for v in args.truths.split(",")]
        voices = [sl_truth(args.seed, k) for k in ks]
    else:
        ks = [int(v) for v in args.patches.split(",")]
        voices = ks
    sg, plan = song(voices)
    if args.out:
        wav = Path(args.out)
        mf.record_if_needed(sg, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
    else:
        rate, left, _ = vgm2wav.render(vgm.read(sg.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
        x = np.array(left, dtype=float)
    x = x - np.median(x)
    # 録音と曲の時刻のずれは、探り音色だけの音の終わりで 1 つに決め、どの音も予定の離す時刻から窓を置く。音ごとに大きさで切り出すと、
    # 速い DR で深い SL に下がる音（実チップの正解の DR 8・SL 10）は替える前の大きい区間が 0.06 秒で短すぎて捨てられ、区間が替えた時刻から
    # 始まって、予定の頭から HW_LATE より離れた 1.0・1.5 秒の音が見つからなかった
    notes = mf.hw_notes_at(x, rate, [p[2] for p in plan])
    ends = [n[1] - (t + REF_HOLD) for (i, ts, t), n in zip(plan, notes) if ts is None and n is not None]
    if not ends:
        raise SystemExit("no reference note found")
    shift = float(np.median(ends))
    log(f"shift {shift:.3f} s (from {len(ends)} reference notes; spread {min(ends) - shift:+.3f}..{max(ends) - shift:+.3f})")
    out, tally = [], {}
    per = len(TS) + 1
    for i, (k, v) in enumerate(zip(ks, voices)):
        drops = {ts: [] for ts in TS}
        for r in range(REPEAT):
            base = (i * REPEAT + r) * per
            t_ref = plan[base + per - 1][2]
            ref = rms_db(x, rate, t_ref + REF_HOLD + shift)
            for j, ts in enumerate(TS):
                t = plan[base + j][2]
                drops[ts].append(round(ref - rms_db(x, rate, t + ts + AFTER + shift), 2))
        sl, means, why = decide(drops)
        head = (f"truth {k}: AR {v['C.AR']} DR {v['C.DR']} SL {v['C.SL']} KSR {v['C.KR']} KSL {v['C.KSL']}" if isinstance(v, dict)
                else f"patch {k}")
        log(f"{head}: drops {drops} -> SL {sl} ({why})")
        e = {"key": k, "drops": {str(t): d for t, d in drops.items()}, "sl": sl, "why": why}
        if isinstance(v, dict):
            res = "undecided" if sl is None else ("hit" if sl == v["C.SL"] else "MISS")
            tally[res] = tally.get(res, 0) + 1
            log(f"    truth: {res}")
            e["truth_sl"] = v["C.SL"]
        out.append(e)
    if tally:
        log(f"tally {tally}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
