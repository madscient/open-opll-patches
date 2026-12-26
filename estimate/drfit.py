"""内蔵音色のキャリアの DR と SL を、押している間の大きさの形で当てる。

    py estimate/drfit.py truth --seed S --truths 1,...,8 --engine DLL
    py estimate/drfit.py hwtruth --seed S --truths 1,...,8 --engine DLL --port COMn --device N --out REC.wav
    py estimate/drfit.py rom --engine DLL --rec out/hw/rrfit/rom_take1.wav [--patches 1,...,15]

メロディのチャンネルで DAC に出るのはキャリアだけで、押している間の大きさは主にキャリアのエンベロープで決まる（アタックの後、DR で SL まで
下がり、EGT 0 なら RR で下がり続け、EGT 1 なら止まる）。音は rrfit の曲（LFO を止めてブロック 4 で HOLD 秒押す）で鳴らし、大きさ（220Hz の
1 周期の窓の、平均を引いた分散。STEP 秒ごと）を最大で揃え、キャリアだけのユーザー音色（同じ MULT・DC・AR・KSR・EGT・RR、DR 0〜15・SL 0〜15）
を模型で同じ形に描いた大きさと、最大の後 FIT_FROM 秒から離す前までの差の 2 乗の平均の平方根（dB）で比べる。
"""
import argparse
import json
import math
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
import rrfit as rf  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

STEP = 0.005
FIT_FROM = 0.005
ABOVE_FLOOR = 15.0
BELOW_PEAK = 50.0
# 最良からこの差の内の候補を残し、最良の差が FIT_MAX より大きければ合う候補が無いとする。モジュレータの FB が大きい音（5〜7）は、モジュレータが
# 減ると出力の大きさが 1〜2dB 動き、キャリアだけの候補と正解でも 1.7dB 前後の差が残った（模型の乱数の正解 m1）。SL は 3dB 刻みなので、隣の
# SL まで残す幅にした
TOL_DB = 1.0
FIT_MAX = 2.0


def curve(x, rate, t_on, t_off, floor):
    """キーオンから離す前までの大きさ（dB、最大を 0）と、最大の時刻からの時刻。雑音の床から ABOVE_FLOOR 上に無い点は NaN"""
    a, b = int((t_on - 0.002) * rate), int((t_off - 0.02) * rate)
    t, lv = rf.level(x, rate, a, b, hop_s=STEP)
    ipk = int(np.argmax(lv))
    peak = float(lv[ipk])
    out = lv - peak
    # 模型には床が無く、消えた音どうしを −200dB 前後で比べて差が 50dB を越えた（EGT 0 で押している間に消える正解）。最大から BELOW_PEAK
    # より下も比べない
    out[(lv < floor + ABOVE_FLOOR) | (out < -BELOW_PEAK)] = np.nan
    return t - t[ipk], out


def carrier_voice(cm, dc, ar, dr, sl, egt, rr, ksr):
    return dict(mf.HOLD_BASE, **{"C.ML": cm, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": dc, "M.TL": 63, "M.AR": 0,
                                 "C.AR": ar, "C.DR": dr, "C.SL": sl, "C.EG": egt, "C.RR": rr, "C.KR": ksr})


def cand_table(engine, cm, dc, ar, egt, rr, ksr, hold, mod=None):
    """(DR, SL) ごとの模型の大きさの形（curve と同じ形）。mod を与えると、キャリアだけでなくそのモジュレータの値（{"M.TL": …} の形）を
    付けた音色で描く（変調の深い音で、モジュレータによる出力の大きさのずれも模型に入れる）"""
    keys = [(dr, sl) for dr in range(16) for sl in range(16)]
    voices = [dict(carrier_voice(cm, dc, ar, dr, sl, egt, rr, ksr), **(mod or {})) for dr, sl in keys]
    song, nominal = rf.rr_song(voices, hold=hold, rel=0.05, gap=0.05, repeat=1, kill_egt=True)
    rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
    x = np.array(left, dtype=float)
    x = x - np.median(x)
    return {k: curve(x, rate, t_on, t_off, -200.0) for k, (t_on, t_off) in zip(keys, nominal)}


def dist(obs, model):
    """2 つの形の、最大の後 FIT_FROM 秒から、両方が NaN でない点の差の 2 乗の平均の平方根"""
    # 両方が有効な点だけで比べる。模型の NaN（最大から BELOW_PEAK より下）を −120dB で埋めると、打ち切りの境目の時刻のわずかなずれで
    # 70dB の差の点が数個でき、正解の候補の差が 4.85 に跳ねた（模型の乱数の正解）。模型の側が観測より 2 割より多く先に消えれば合わないとする
    to, lo = obs
    tm, lm = model
    sel = (to >= FIT_FROM) & ~np.isnan(lo)
    if sel.sum() < 20:
        return math.inf
    valid = ~np.isnan(lm)
    lm_i = np.interp(to[sel], tm[valid], lm[valid], left=np.nan, right=np.nan)
    ok = (np.interp(to[sel], tm, valid.astype(float), left=0.0, right=0.0) > 0.999) & ~np.isnan(lm_i)
    if ok.sum() < max(20, 0.8 * sel.sum()):
        return math.inf
    return float(np.sqrt(np.mean((lo[sel][ok] - lm_i[ok]) ** 2)))


def decide(curves, table, log):
    scores = {k: max(dist(c, m) for c in curves) for k, m in table.items()}
    ranked = sorted(scores, key=scores.get)
    best = scores[ranked[0]]
    ok = [k for k in ranked if scores[k] <= best + TOL_DB] if best <= FIT_MAX else []
    log("    best: " + "; ".join(f"DR {k[0]} SL {k[1]} {scores[k]:.2f}" for k in ranked[:6]))
    drs, sls = sorted({k[0] for k in ok}), sorted({k[1] for k in ok})
    log(f"    within: DR {drs} SL {sls} ({len(ok)} pairs)")
    return ok, scores


def dr_truth(seed, k):
    """確かめに使う乱数のユーザー音色。キャリアの DR・SL・EGT・RR・KSR と AR 10〜15、モジュレータの値は乱数"""
    rng = random.Random(f"drfit-{seed}-{k}")
    v = {name: 0 for name in op.FIELDS}
    v.update({"C.ML": rng.choice([0, 1, 2]), "M.ML": rng.choice([0, 1, 2, 3]), "M.FB": rng.randrange(8), "M.DM": rng.randrange(2),
              "C.DC": rng.randrange(2), "M.TL": rng.randrange(14, 46), "C.KR": rng.randrange(2), "M.KR": rng.randrange(2),
              "C.AR": rng.randint(10, 15), "C.DR": rng.randint(0, 8), "C.SL": rng.randrange(16), "C.EG": rng.randrange(2),
              "C.RR": rng.randint(0, 6), "M.AR": rng.randint(8, 15), "M.DR": rng.randint(0, 8), "M.SL": rng.randrange(16),
              "M.EG": 1, "M.RR": rng.randrange(16)})
    return v


def rec_shift(x, rate, nominal):
    """録音全体のずれ（見つけた音の頭と予定の差の中央値）"""
    found = mf.hw_notes_at(x, rate, [t for t, _ in nominal])
    shifts = [f[0] - t for f, (t, _) in zip(found, nominal) if f is not None]
    return float(np.median(shifts)) if shifts else 0.0


def fit(x, rate, nominal, items, engine, log, repeat=rf.REPEAT, hold=rf.HOLD, shift=None):
    """items は音色ごとの (名前, (C.MULT, DC, AR, EGT, RR, KSR), 正解の (DR, SL) か None[, モジュレータの値])。shift は録音全体のずれ
    （与えなければ nominal から推す）"""
    x = x - np.median(x)
    floor = rf.floor_db(x, rate)
    if shift is None:
        shift = rec_shift(x, rate, nominal)
    log(f"recording shift {shift:.3f} s; floor {floor:.1f} dB")
    tables = {}
    out = []
    for j, item in enumerate(items):
        name, key, truth = item[:3]
        mod = item[3] if len(item) > 3 else None
        curves = [curve(x, rate, t_on + shift, t_off + shift, floor) for t_on, t_off in nominal[j * repeat:(j + 1) * repeat]]
        log(f"{name}: (C.MULT, DC, AR, EGT, RR, KSR) = {key}" + (f"; modulator {mod}" if mod else "")
            + (f"; truth (DR, SL) = {truth}" if truth else ""))
        tkey = (key, tuple(sorted(mod.items())) if mod else None)
        if tkey not in tables:
            tables[tkey] = cand_table(engine, *key, hold, mod)
        ok, scores = decide(curves, tables[tkey], log)
        if truth:
            t = tuple(truth)
            # DR 0 なら SL は、SL 0 なら DR は音に効かない。その値は問わない
            same = [k for k in ok if (k[0] == t[0] or t[1] == 0) and (k[1] == t[1] or t[0] == 0)]
            drs, sls = {k[0] for k in ok}, {k[1] for k in ok}
            dr_v = "any" if t[1] == 0 else ("ok" if drs == {t[0]} else ("set" if t[0] in drs else "WRONG"))
            sl_v = "any" if t[0] == 0 else ("ok" if sls == {t[1]} else ("set" if t[1] in sls else "WRONG"))
            log(f"    truth score {scores[t]:.2f}: " + ("inside" if same else "OUTSIDE") + ("" if not ok else f"; DR {dr_v} SL {sl_v}"))
        out.append({"name": name, "key": key, "truth": truth, "ok": ok, "scores": {f"{k[0]},{k[1]}": v for k, v in scores.items()}})
    return out


# 内蔵音色のキャリアの (MULT, DC, AR, EGT, RR, KSR)。AR・KSR は arfit.py、(EGT, RR) は rrfit.py で読んだ値（組 (0, 0)〜(1, 7) は (1, 7) で描く）。
# 速い AR（12 以上）は 15 で描く
ROM = {1: (1, 1, 7, 1, 7, 0), 2: (1, 0, 15, 0, 3, 0), 3: (1, 0, 15, 0, 3, 0), 4: (1, 0, 6, 1, 7, 0), 5: (1, 0, 7, 1, 8, 0),
       6: (2, 0, 7, 1, 8, 0), 7: (1, 0, 8, 1, 7, 0), 8: (1, 1, 7, 1, 7, 0), 9: (1, 0, 6, 1, 7, 0), 10: (1, 1, 15, 1, 7, 0),
       11: (1, 1, 15, 0, 4, 0), 12: (1, 0, 15, 0, 2, 0), 13: (0, 0, 15, 0, 4, 0), 14: (1, 0, 9, 0, 2, 0), 15: (1, 0, 15, 0, 3, 0)}


# モジュレータが減衰しない（modfit.py の読みで「しない」）うえに、MULT・TL・FB・DM が 1 つに決まっている内蔵音色のモジュレータ。AR は読めていない
# ので 15 で描く
ROM_MOD = {1: {"M.ML": 1, "M.TL": 30, "M.FB": 7, "M.DM": 0}, 5: {"M.ML": 2, "M.TL": 30, "M.FB": 6, "M.DM": 0},
           6: {"M.ML": 1, "M.TL": 22, "M.FB": 5, "M.DM": 0}}
ROM_MOD = {k: dict(v, **{"M.AR": 15, "M.DR": 0, "M.SL": 0, "M.EG": 1, "M.KSL": 0, "M.KR": 0}) for k, v in ROM_MOD.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="キャリアの DR と SL を押している間の大きさの形で当てる")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("truth", "hwtruth"):
        s = sub.add_parser(name)
        s.add_argument("--seed", required=True)
        s.add_argument("--truths", required=True)
        s.add_argument("--engine", required=True)
        s.add_argument("--json")
        if name == "hwtruth":
            s.add_argument("--port", required=True)
            s.add_argument("--device", required=True)
            s.add_argument("--out", required=True)
    rm = sub.add_parser("rom", help="rrfit の rom の録音（同じ曲）を使う")
    rm.add_argument("--engine", required=True)
    rm.add_argument("--rec", required=True)
    rm.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    rm.add_argument("--json")
    for s in (sub.choices["truth"], sub.choices["hwtruth"], rm):
        s.add_argument("--full", action="store_true", help="候補にモジュレータを付ける（正解はその値、内蔵音色は ROM_MOD の音色だけ）")
    args = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    if args.cmd in ("truth", "hwtruth"):
        ks = [int(v) for v in args.truths.split(",")]
        truths = [dr_truth(args.seed, k) for k in ks]
        song, nominal = rf.rr_song(truths)
        if args.cmd == "hwtruth":
            wav = Path(args.out)
            mf.record_if_needed(song, wav, args.port, args.device)
            rate, x = hwcheck.read_wav(str(wav))
            x = np.asarray(x, dtype=float)
        else:
            rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
            x = np.array(left, dtype=float)
        items = [(f"truth {k} (M.TL {v['M.TL']} M.DR {v['M.DR']} M.SL {v['M.SL']} FB {v['M.FB']})",
                  (v["C.ML"], v["C.DC"], v["C.AR"], v["C.EG"], v["C.RR"], v["C.KR"]), (v["C.DR"], v["C.SL"]))
                 + (({n: v[n] for n in op.FIELDS if n.startswith("M.")},) if args.full else ()) for k, v in zip(ks, truths)]
        out = fit(x, rate, nominal, items, args.engine, log)
    else:
        # rrfit の rom の曲は全部の音色を順に鳴らしているので、その並びのまま取り出す
        allk = list(range(1, 16))
        song, nominal_all = rf.rr_song(allk)
        rate, x = hwcheck.read_wav(args.rec)
        x = np.asarray(x, dtype=float)
        ks = [int(v) for v in args.patches.split(",")]
        nominal = [nominal_all[(k - 1) * rf.REPEAT + r] for k in ks for r in range(rf.REPEAT)]
        items = [(f"patch {k}", ROM[k], None) + ((ROM_MOD[k],) if args.full and k in ROM_MOD else ()) for k in ks]
        # ずれは曲の全部の音から推す。選んだ音色の 6 音だけから推すと、音の割り当てがずれて別の音色の音を測った（音色 1・5・6 だけを当てた時）
        shift = rec_shift(x - np.median(x), rate, nominal_all)
        out = fit(x, rate, nominal, items, args.engine, log, shift=shift)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
