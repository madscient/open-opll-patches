"""旋律の内蔵音色のキャリアの KSL を、音色番号の切り替えの跳びをブロックごとに比べて、実チップの上で決める。

    py analysis/kslswitch.py run --patches 1,2,... --port COMn --device N [--takes 2] [--reuse] [--out-dir DIR] [--json OUT.json]
    py analysis/kslswitch.py run --truth-seed S --truths 1,2,... --port COMn --device N ...
    py analysis/kslswitch.py summarize OUT.json

内蔵音色を鳴らし、持続の所（頭から SWITCH 秒）でユーザー音色（物差し。キャリアは DR = 0・SL = 0・EGT = 1 で平らに続き、KSL を 0〜3 に振る。
モジュレータは AR = 0・TL = 63 で鳴らさない）に替える。エンベロープは替えても続くので、替えた瞬間の大きさの跳びは、波形の違い
（変調の有無、半波整流）の分と、キャリアの KSL の違いの分の和になる。波形の違いの分はブロックによらない（FM の電力は変調の深さによらない、
と見る。**推測**）ので、正しい KSL の物差しでは、跳びがブロックによらず一定になる。ブロック BLOCKS（F-Num 290）ごとに跳びを測り、跳びの
ブロックをまたいだ標準偏差が最小の KSL を選ぶ。次点の標準偏差がその TIE 倍より小さければ決まらない。TAKES 回で同じ値のときだけ決まったとする。
跳びは、替える前 12〜2ms と替えた後 3〜13ms の 2ms の窓の電力（dB）をそれぞれ直線で当てはめ、替えた時刻での差。書き込みが遅れた音
を拾わないよう、候補ごとに COUNT 音の中央値を取る。ブロック 1・2 は、アナログ段の低い側（50Hz で −6dB）が倍音の多い音と
正弦波で違って効くので使わない。録音の間は TEST の b1 で LFO を止める。
--truth-seed は道具の確かめで、内蔵音色の代わりに、答えの KSL の分かる乱数のユーザー音色（モジュレータも鳴る）を鳴らし、替える時刻に
ユーザー音色の 8 バイトを物差しに書き換える。
"""
import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "harness"))
import hwcheck  # noqa: E402
import opllpatch as op  # noqa: E402
import rhythmfit as rf  # noqa: E402
import vgm  # noqa: E402

R = vgm.VGM_RATE
FNUM = 290
BLOCKS = [3, 4, 5, 6, 7]
SWITCH = 0.08
HOLD, GAP = 0.2, 0.3
COUNT = 3
VOLUME = 4
TIE = 2.0
TIE_FLOOR = 0.1
RULER = {"M.AM": 0, "M.PM": 0, "M.EG": 1, "M.KR": 0, "M.ML": 1, "C.AM": 0, "C.PM": 0, "C.EG": 1, "C.KR": 0, "C.ML": 1,
         "M.KSL": 0, "M.TL": 63, "C.KSL": 0, "C.DC": 0, "M.DM": 0, "M.FB": 0,
         "M.AR": 0, "M.DR": 0, "C.AR": 15, "C.DR": 0, "M.SL": 0, "M.RR": 0, "C.SL": 0, "C.RR": 15}
# 物差しの RR は 15。持続の間は EGT = 1 で平らなので効かず、離した後に速く消える。RR = 0 では離しても鳴り続け、次の音の前の静けさが
# 無くなって頭を見失った（乱数の正解で 70 音中 61〜70 音）


def note_list():
    """[(種類, ブロック, 値, 離す秒, 間)]。種類は "target"（内蔵音色だけ）と "ruler"（替える。値は物差しの KSL）。rhythmfit.Take の揃え方の
    ために、どのブロックも最初の 2 音は "target" にする"""
    notes = []
    for block in BLOCKS:
        notes += [("target", block, {}, HOLD, GAP)] * 2
        for k in range(4):
            notes += [("ruler", block, {"C.KSL": k}, HOLD, GAP)] * COUNT
    return notes


def make_song(notes, patch=None, truth=None):
    """patch: 内蔵音色の番号。truth: 内蔵音色の代わりに鳴らすユーザー音色の値"""
    events = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, FNUM & 0xFF)]
    t = rf.LEAD
    for kind, block, values, hold, gap in notes:
        key = (block << 1) | (FNUM >> 8)
        pre = round((t - rf.PRE) * R)
        ruler = op.encode(dict(RULER, **values))
        # 替えない音も、離す時刻に物差しへ替えて速く消す（内蔵音色や乱数の正解の解放が遅いと、次の音の頭を見失う）
        off = round((t + hold) * R)
        if truth is None:
            events += [(pre, 0x20, key), (pre, 0x30, (patch << 4) | VOLUME)] + [(pre, i, v) for i, v in enumerate(ruler)]
            events.append((round((t + SWITCH) * R) if kind == "ruler" else off, 0x30, VOLUME))
        else:
            events += [(pre, 0x20, key), (pre, 0x30, VOLUME)] + [(pre, i, v) for i, v in enumerate(op.encode(truth))]
            events += [(round((t + SWITCH) * R) if kind == "ruler" else off, i, v) for i, v in enumerate(ruler)]
        events += [(round(t * R), 0x20, 0x10 | key), (round((t + hold) * R), 0x20, key)]
        t += hold + gap
    events.append((round(t * R), 0x0F, 0x00))
    events.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", hwcheck.CLOCK)
    for tt, reg, val in events:
        w.wait(tt - w.time)
        w.write(reg, val)
    w.wait(round(t * R) - w.time)
    return w


def jump(take, i):
    """替えた時刻での大きさの跳び（dB。替えた後 − 替える前）"""
    if take.onsets[i] is None:
        return math.nan
    t0 = take.onsets[i] + SWITCH
    a = np.arange(-0.012, -0.002, 0.0005)
    b = np.arange(0.003, 0.013, 0.0005)
    pa = np.polyfit(a, take.db(t0 + a, 0.002), 1)
    pb = np.polyfit(b, take.db(t0 + b, 0.002), 1)
    return float(np.polyval(pb, 0.0) - np.polyval(pa, 0.0))


def run_take(stem, args, log, patch=None, truth=None):
    notes = note_list()
    song = make_song(notes, patch, truth)
    vgm_path, wav_path = Path(str(stem) + ".vgm"), Path(str(stem) + ".wav")
    if args.reuse and wav_path.exists() and vgm_path.exists() and vgm_path.read_bytes() == song.to_bytes():
        log(f"      reuse {wav_path.name}")
    else:
        song.save(str(vgm_path))
        cmd = [sys.executable, str(ROOT / "harness" / "vgm2hw.py"), str(vgm_path), "--port", args.port,
               "--record", str(wav_path), "--device", str(args.device)]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            raise SystemExit(f"vgm2hw failed: {r.stderr[-500:]}")
    take = rf.Take(str(wav_path), notes)
    if take.missing:
        log(f"      {wav_path.name}: {take.missing} notes not found")
    jumps = {k: {} for k in range(4)}
    for block in BLOCKS:
        for k in range(4):
            js = [jump(take, i) for i, n in enumerate(notes) if n[1] == block and n[0] == "ruler" and n[2]["C.KSL"] == k]
            js = [j for j in js if not math.isnan(j)]
            jumps[k][block] = float(np.median(js)) if js else math.nan
    # 数字の出ないブロックがある候補は比べない（見失った音で選んでいた）
    spread = {k: (float(np.std(list(d.values()))) if not any(math.isnan(v) for v in d.values()) else math.inf) for k, d in jumps.items()}
    order = sorted(spread, key=spread.get)
    best = order[0]
    tie = math.isinf(spread[best]) or spread[order[1]] < TIE * max(spread[best], TIE_FLOOR)
    log(f"    KSL = {best} (spread {spread[best]:.2f} dB, next KSL {order[1]} {spread[order[1]]:.2f} dB)" + (" -> tie, not decided" if tie else ""))
    for k in range(4):
        log(f"      ruler KSL {k}: jump by block " + " ".join(f"{b}:{j:+.1f}" for b, j in jumps[k].items()))
    return {"best": best, "tie": tie, "spread": spread, "jumps": jumps}


def truth_patch(seed, k):
    """道具の確かめに使う乱数のユーザー音色（k は 1 から）。持続の所で替えるので、キャリアは AR 12〜15・DR = 0・EGT = 1 で平らに続ける。
    モジュレータは鳴らす（乱数）。AM・VIB は切る"""
    rng = random.Random(f"kslswitch-{seed}-{k}")
    p = op.random_patch(rng)
    p.update({"C.AR": rng.randrange(12, 16), "C.DR": 0, "C.EG": 1, "C.AM": 0, "C.PM": 0, "M.AM": 0, "M.PM": 0})
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description="旋律の内蔵音色のキャリアの KSL を、切り替えの跳びをブロックごとに比べて決める")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rn = sub.add_parser("run")
    rn.add_argument("--patches", default="")
    rn.add_argument("--truth-seed")
    rn.add_argument("--truths", default="1")
    rn.add_argument("--port", required=True)
    rn.add_argument("--device", required=True)
    rn.add_argument("--takes", type=int, default=2)
    rn.add_argument("--reuse", action="store_true")
    rn.add_argument("--out-dir", default=str(ROOT / "out" / "hw" / "kslswitch"))
    rn.add_argument("--json")
    sm = sub.add_parser("summarize")
    sm.add_argument("json")
    args = ap.parse_args(argv)
    if args.cmd == "summarize":
        for r in json.loads(Path(args.json).read_text(encoding="utf-8")):
            bests = [t["best"] for t in r["takes"]]
            ok = all(b == bests[0] for b in bests) and not any(t["tie"] for t in r["takes"])
            name = f"patch {r['patch']:2d}" if r.get("patch") else f"truth {r['truth_k']} (KSL {r['truth_ksl']})"
            mark = "" if r.get("patch") else ("" if not ok else ("  ok" if bests[0] == r["truth_ksl"] else "  WRONG"))
            print(f"{name}: KSL " + (str(bests[0]) if ok else f"not decided {bests}") + mark)
        return 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(s):
        print(s, flush=True)

    results = []
    jobs = ([("patch", int(p)) for p in args.patches.split(",") if p] if not args.truth_seed
            else [("truth", int(k)) for k in args.truths.split(",")])
    for kind, k in jobs:
        truth = truth_patch(args.truth_seed, k) if kind == "truth" else None
        log(f"{kind} {k}" + (f": carrier KSL {truth['C.KSL']}" if truth else ""))
        takes = []
        for n in range(args.takes):
            log(f"  take {n + 1}")
            stem = out_dir / (f"p{k:02d}_t{n + 1}" if kind == "patch" else f"truth{args.truth_seed}-{k}_t{n + 1}")
            takes.append(run_take(stem, args, log, patch=k if kind == "patch" else None, truth=truth))
        results.append({"patch": k if kind == "patch" else None, "truth_k": k if truth else None,
                        "truth_ksl": truth["C.KSL"] if truth else None, "truth": truth, "takes": takes})
        if args.json:
            Path(args.json).write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
