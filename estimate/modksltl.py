"""減衰するモジュレータの KSL と TL を、押したままの音の窓ごとの実効の TL から、modrrfit で読んだ減衰 L(t) を引いて当てる。

    py estimate/modksltl.py truth --seed S --truths 1,...,12 --engine DLL [--json OUT]                                        # 模型
    py estimate/modksltl.py truth --seed S --truths 1,...,12 --engine DLL --port COMn --device N --out PREFIX [--json OUT]       # 実チップ
    py estimate/modksltl.py rom --ksl-json ROMKSL.json --curves A.json,B.json [--json OUT]
    py estimate/modksltl.py again --json-in TRUTH.json                                                                         # 判定し直す

modfit の romkslは、ブロック 2・4・6 の押したままの音の窓（0.5・0.8・1.5・2.5 秒から SPAN 秒）ごとに、モジュレータの KSL を κ に
して描いた候補から、KSL を除いた実効の TL（音色の TL + その時刻のモジュレータの減衰 L）の集合を出す。modrrfit の L(t)（ブロックごと）を
窓の真ん中の時刻で補間して引くと、正しい KSL なら、残る TL が窓とブロックによらず同じになる。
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
import modrrfit as mr  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

TOL = 1.0         # 引いた TL の集合を、この段だけ広げて重ねる（音色 7 の KSL は重なりに ±1 段の余裕を持たせて決まった）
MIN_BLOCKS = 2    # KSL はブロックの間の違いで決まる。1 ブロックの窓だけで重なった KSL は数えない（内蔵音色 6 で、ブロック 6 だけの窓で KSL 1 が、ブロック 2 だけの窓で KSL 3 が残った）
EDGE = 0.05       # L(t) の点の範囲から、これだけ外の時刻までは端の点で補う


def kt_truth(seed, k):
    """確かめに使う乱数のユーザー音色。モジュレータはゆっくり減衰し（DR 1〜5、SL 3〜12、EGT・RR も乱数で RR は 0〜2）、KSL・TL も乱数。
    キャリアは平ら"""
    rng = random.Random(f"modksltl-{seed}-{k}")
    return dict(mf.HOLD_BASE, **{"C.ML": rng.choice(mf.MULTS), "M.ML": rng.choice(mf.MULTS), "M.FB": rng.randrange(8),
                                 "M.DM": rng.randrange(2), "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 31),
                                 "M.KSL": rng.randrange(4), "M.AR": rng.randrange(12, 16), "M.DR": rng.randrange(1, 6),
                                 "M.SL": rng.randrange(3, 13), "M.KR": rng.randrange(2), "M.EG": rng.randrange(2),
                                 "M.RR": rng.choice([0, 1, 2])})


def level_fn(curve_list):
    """同じ音色・同じブロックの L(t)（録音ごとの {時刻: (集合, 誤差, 見えない)} の並び）の点を合わせ、時刻で線形に補間する関数。
    点の範囲から EDGE より外は None。点の欠けた所では折れ目を越えて補う（内蔵音色 7 のブロック 2 で TL を 1 段高く出した）"""
    pts = sorted(p for c in curve_list for p in mr.points(c))
    if len(pts) < 2:
        return lambda t: None
    ts = np.array([p[0] for p in pts])
    vs = np.array([p[1] for p in pts])

    def f(t):
        if t < ts[0] - EDGE or t > ts[-1] + EDGE:
            return None
        return float(np.interp(t, ts, vs))
    return f


def window_level(f, a, n=64):
    """窓 [a, a + SPAN] の L(t) を、line_vector の重み（SUB_N 本の短い窓のハン窓の 2 乗の和）で、側帯の電力（10^(−0.75 L / 10) に比例）
    として平均し、1 つの L にまとめる。line_vector は短い窓の電力の平均なので、窓の中で L が動くと、側帯の強い（L の小さい）側に寄る"""
    ts = a + np.linspace(0, mf.SPAN, n)
    vals = [f(t) for t in ts]
    if any(v is None for v in vals):
        return None
    w = np.zeros(n)
    for j in range(mf.SUB_N):
        u = ts - (a + j * mf.BEAT / mf.SUB_N)
        inside = (u >= 0) & (u <= mf.SUB)
        w[inside] += np.sin(np.pi * u[inside] / mf.SUB) ** 4
    p = np.sum(w * 10 ** (-0.75 * np.array(vals) / 10)) / np.sum(w)
    return float(-10 / 0.75 * np.log10(p))


def ksl_tl(rows, levels, log):
    """rows は romksl の表の行 [KSL, ブロック, 窓の頭, 最良の誤差, 最良の TL, TIE の内の TL の集合]、levels は {ブロック: L(t) の関数}。
    KSL ごとに、使える窓（合っていて、TL が上限 63 に張り付かず、窓の全体で L が読める）の「集合 − 窓の L（window_level）」を ±TOL 広げて
    重ね、MIN_BLOCKS 以上の
    ブロックの窓で重なる KSL と、その TL の範囲を返す。{KSL: (TL のリスト, 窓の数, ブロックの数)}"""
    out = {}
    for kappa in range(4):
        lo, hi, used = -99.0, 199.0, []
        for kk, b, a, err, _best, tie in rows:
            if kk != kappa:
                continue
            L = window_level(levels.get(b, lambda t: None), a)
            if L is None or err > mf.FIT_MAX or 63 in tie:
                continue
            lo, hi = max(lo, min(tie) - L - TOL), min(hi, max(tie) - L + TOL)
            used.append((b, a, round(min(tie) - L, 1), round(max(tie) - L, 1)))
        tl = list(range(int(np.ceil(lo)), int(np.floor(hi)) + 1)) if used else []
        nb = len({u[0] for u in used})
        out[kappa] = (tl, len(used), nb)
        log(f"    KSL {kappa}: TL {tl if tl else 'none'} from {len(used)} windows in {nb} blocks: "
            + " ".join(f"b{b}@{a}:{x}..{y}" for b, a, x, y in used))
    good = {k: v for k, v in out.items() if v[0] and v[2] >= MIN_BLOCKS}
    log(f"    -> KSL {sorted(good)}" + (f", TL {good[next(iter(good))][0]}" if len(good) == 1 else ""))
    return good, out


def judge(rows, levels, truth, log):
    """正解との突き合わせ。KSL が 1 つに決まり、それが正解で、TL の範囲に正解が入れば当たり"""
    if rows is None:
        r = "undecided"
    else:
        good, _ = ksl_tl(rows, levels, log)
        if len(good) != 1:
            r = "undecided" if truth["M.KSL"] in good or not good else "MISS (KSL outside)"
        else:
            kappa, (tl, _, _) = next(iter(good.items()))
            r = ("hit" if truth["M.TL"] in tl else "MISS (TL outside)") if kappa == truth["M.KSL"] else "MISS (KSL)"
    log(f"    truth: {r}")
    return r


def window_vectors(x, rate, notes, i0):
    """voice_song の i0 番目から 3 ブロックの音の、{ブロック: {窓の頭: 線の大きさ}}"""
    out = {}
    for j, b in enumerate(mf.KSL_BLOCKS):
        note = notes[i0 + j]
        if note is None:
            return None
        t0, t1 = note
        out[b] = {a: mf.line_vector(x, rate, t0 + a, mf.unit_of(b)) for a in mf.ROM_WINDOWS if t0 + a + mf.SPAN <= t1 - 0.01}
    return out


def get_audio(song, engine, out, port, device):
    if out:
        wav = Path(out)
        mf.record_if_needed(song, wav, port, device)
        rate, x = hwcheck.read_wav(str(wav))
    else:
        rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
        x = np.array(left, dtype=float)
    return rate, x - np.median(x)


def main(argv=None):
    ap = argparse.ArgumentParser(description="減衰するモジュレータの KSL と TL を、窓ごとの実効の TL から L(t) を引いて当てる")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("truth", help="乱数の正解で確かめる（--out があれば実チップで PREFIX_ksl.wav と PREFIX_eg.wav を録る。無ければ模型）")
    tr.add_argument("--seed", required=True)
    tr.add_argument("--truths", required=True)
    tr.add_argument("--engine", required=True)
    tr.add_argument("--port")
    tr.add_argument("--device")
    tr.add_argument("--out")
    tr.add_argument("--json")
    rm = sub.add_parser("rom", help="内蔵音色を、romksl の JSON と modrrfit の rom の JSON から当てる")
    rm.add_argument("--ksl-json", required=True)
    rm.add_argument("--curves", required=True, help="modrrfit rom の JSON（カンマで区切って複数。L(t) の点を合わせる）")
    rm.add_argument("--json")
    ag = sub.add_parser("again", help="truth の JSON（窓の表と L(t)）を判定し直す")
    ag.add_argument("--json-in", required=True)
    args = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    out = []
    if args.cmd == "again":
        tally = {}
        for e in json.loads(Path(args.json_in).read_text(encoding="utf-8")):
            log(f"truth {e['key']}: {e['truth']}")
            levels = {int(b): level_fn([{float(t): o for t, o in c.items()}]) for b, c in e["curves"].items()}
            r = judge(e["rows"], levels, e["truth"], log)
            tally[r] = tally.get(r, 0) + 1
        log(f"tally {tally}")
        return 0
    if args.cmd == "rom":
        ksl = {e["key"]: e for e in json.loads(Path(args.ksl_json).read_text(encoding="utf-8")) if e.get("table")}
        curves = {}
        for path in args.curves.split(","):
            for e in json.loads(Path(path).read_text(encoding="utf-8")):
                for b, c in e["curves"].items():
                    curves.setdefault((e["key"], int(b)), []).append({float(t): o for t, o in c.items()})
        for k in sorted(ksl):
            log(f"patch {k}")
            levels = {b: level_fn(curves.get((k, b), [])) for b in mf.KSL_BLOCKS}
            good, _ = ksl_tl(ksl[k]["table"], levels, log)
            out.append({"key": k, "ksl": {str(a): v for a, v in good.items()}})
    else:
        ks = [int(v) for v in args.truths.split(",")]
        voices = [kt_truth(args.seed, k) for k in ks]
        probes = [mf.eg_probe((v["C.ML"], v["M.ML"]), v["M.FB"], v["M.DM"], v["C.DC"]) for v in voices]
        prefix = args.out[:-4] if args.out and args.out.endswith(".wav") else args.out
        rate_k, xk = get_audio(mf.voice_song(voices, mf.ROM_HOLD, mf.ROM_GAP), args.engine, prefix and prefix + "_ksl.wav", args.port, args.device)
        notes_k = mf.hw_notes(xk, rate_k, len(voices) * len(mf.KSL_BLOCKS), mf.ROM_HOLD, mf.ROM_GAP)
        song, nominal = mf.eg_song(voices, probes, ts_list=mr.LONG_TS)
        rate_e, xe = get_audio(song, args.engine, prefix and prefix + "_eg.wav", args.port, args.device)
        notes_e = mf.hw_notes_at(xe, rate_e, nominal)
        n_ts = len(mr.LONG_TS)
        tally = {}
        for i, (k, v, probe) in enumerate(zip(ks, voices, probes)):
            log(f"truth {k}: MULT {(v['C.ML'], v['M.ML'])} FB {v['M.FB']} DM {v['M.DM']} DC {v['C.DC']}; TL {v['M.TL']} KSL {v['M.KSL']}; "
                f"AR {v['M.AR']} DR {v['M.DR']} SL {v['M.SL']} KSR {v['M.KR']} EGT {v['M.EG']} RR {v['M.RR']}")
            curves = {}
            for j, b in enumerate(mf.EG_BLOCKS):
                i0 = (i * len(mf.EG_BLOCKS) + j) * n_ts
                curves[b] = mr.measure(xe, rate_e, notes_e[i0:i0 + n_ts], mf.eg_after(args.engine, probe, b), b, mr.LONG_TS)
                log(f"    block {b}: L(t) " + " ".join(f"{t}:{o[0] if len(o[0]) <= 3 else str(o[0][0]) + '..' + str(o[0][-1])}"
                                                   for t, o in curves[b].items()))
            vb = window_vectors(xk, rate_k, notes_k, i * len(mf.KSL_BLOCKS))
            rows = None
            if vb is None:
                log("    a note not found")
            else:
                _, rows = mf.ksl_fit(vb, args.engine, (v["C.ML"], v["M.ML"]), [v["M.FB"]], [v["M.DM"]], [v["C.DC"]], lambda s: None)
            truth = {n: v[n] for n in ("M.TL", "M.KSL", "M.DR", "M.SL", "M.KR", "M.EG", "M.RR")}
            r = judge(rows, {b: level_fn([c]) for b, c in curves.items()}, truth, log)
            tally[r] = tally.get(r, 0) + 1
            out.append({"key": k, "truth": truth, "result": r, "rows": rows,
                        "curves": {str(b): {str(t): o for t, o in c.items()} for b, c in curves.items()}})
        log(f"tally {tally}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
