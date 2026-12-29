"""内蔵音色の持続の音の線の大きさを、模型で描いたユーザー音色の線と突き合わせ、キャリアとモジュレータの MULT、FB、DM、DC と、その時の
モジュレータの実効の TL を選ぶ。

    py estimate/modfit.py fit --rec out/hw/rom_ym2413_take1.wav --patches 12,2 --engine NukedEngineApi.dll [--json OUT.json]
    py estimate/modfit.py truth --seed S --truths 1,2,... --engine NukedEngineApi.dll [--json OUT.json]
    py estimate/modfit.py hwtruth --seed S --truths 1,...,12 --engine DLL --port COMn --device N --out REC.wav [--hold 1.0] [--only K,..]
    py estimate/modfit.py rom --engine DLL --port COMn --device N --out REC.wav [--patches 1,...,15] [--only K,..] [--json OUT.json]

線は、基本（ブロック 4・F-Num 290 で 440Hz）の半分の 220Hz を単位にした位置（チップの標本化 49716Hz で折り返した位置）の、前後 MATCH_HZ の
振幅スペクトルの最大。スペクトルは、うなりの 1 周期に並べた短い窓のパワーの平均（line_vector）。録音は romrec.py の曲のブロック 4 の
5 秒の音を、WINDOWS の時刻から取る（LFO が掛かっているので、窓の中で線が少し揺れる。前後の幅はそのため）。描くのは、エンベロープを平らに保つユーザー音色（キャリアもモジュレータも AR = 15・DR = 0・EGT = 1。
AM・VIB は切る）で、(キャリアの MULT, モジュレータの MULT) の組ごとに FB 0〜7・DM・DC・モジュレータの TL を振る。線の大きさは最大の線に対する
dB で、FLOOR_DB で切って比べる（どちらかが FLOOR_DB より上の単位で、差の 2 乗の平均）。窓ごとに最良の組を選び、(MULT, FB, DM, DC) が
窓をまたいで同じかを見る。TL は窓ごとの実効の値（モジュレータのエンベロープと KSL を含む）で、音色の値の TL ではない。
倍率の組は、全部の組を粗い格子で描いて絞る（fit_vectors）。
`truth` は道具の確かめで、答えの分かる乱数のユーザー音色（エンベロープは平ら）を模型で描いて、同じ手順で当てる。
"""
import argparse
import json
import re
import math
import os
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "harness"))
import hwcheck  # noqa: E402
import opllpatch as op  # noqa: E402
import romrec  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

R = vgm.VGM_RATE
FS_CHIP = 3579545 / 72
UNIT = 220.0
UNITS = range(1, 109)
MATCH_HZ = 8.0
# 実チップには模型に無い線が最大の線の -40〜-48 dB に出る（キャリアの奇数倍や相互変調の位置）。床をそれより上に置く
FLOOR_DB = -40.0
# 実チップの台と取り込みの帯域で、これより上は模型より 1〜2 dB 小さく、ばらつきも大きい
FMAX_HZ = 20000.0
FMIN_LOW_HZ = 300.0
# 24.9kHz より上の線は、220Hz の格子の 4.1Hz 隣（FS_CHIP が 226 × 220Hz より 4.1Hz 低い）に折り返り、格子の上の線とうなる。
# 短い窓の線の大きさはうなりの位相で 1 本あたり 10dB 近く変わり、描いた音と録音の窓の時刻が違うと合わない。うなりは 4.1Hz の
# 整数倍なので、1 周期に等間隔の SUB_N 本の窓のパワーを平均すると、交差の項が消える
BEAT = 1 / (226 * UNIT - FS_CHIP)
SUB, SUB_N = 0.1, 8
SPAN = SUB + BEAT * (SUB_N - 1) / SUB_N
WINDOWS = [0.5, 0.8, 1.5]
# チップのレート（整数）。エンジンはこのレートなら線形補間を通さない。48kHz で描くと補間が高域を削り、19kHz で実チップより 3.7dB 小さかった
RATE = 3579545 // 72
MULTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14]          # 倍率の違う MULT のレジスタ値
RATIO = {0: 0.5, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 12: 12, 14: 15}   # 実チップで測った表
TOP_PAIRS = 8         # 粗い格子での正しい組の順位は、合わなかった 8 個で 1〜7 位だった
FIT_MAX = 5.0         # 最良の誤差（dB の 2 乗の平均）がこれより大きければ、合う組が無いとする
TIE = 0.5             # 最良からこの差の内の候補は区別しない。実チップの乱数の正解 hw1 で、正解の候補は最良から 0.35 以内だった
KEEP = 200
WORKERS = os.cpu_count() or 1
CHUNK_MIN = 64
COARSE_FB = [0, 4, 7]
COARSE_TL = [0, 16, 32, 48]
MEASURE = 0.08
NOTE, GAP = MEASURE + SPAN + 0.03, 0.05
BLOCK, FNUM = 4, 290
HOLD_BASE = {"M.AM": 0, "M.PM": 0, "M.EG": 1, "M.KR": 0, "C.AM": 0, "C.PM": 0, "C.EG": 1, "C.KR": 0,
             "M.KSL": 0, "C.KSL": 0, "M.AR": 15, "M.DR": 0, "C.AR": 15, "C.DR": 0, "M.SL": 0, "M.RR": 15, "C.SL": 0, "C.RR": 15}


def folded(f):
    return abs(f - FS_CHIP * round(f / FS_CHIP))


def unit_of(block):
    """ブロック block・F-Num 290 の基本の半分（線を並べる単位）"""
    return UNIT * 2 ** (block - BLOCK)


def line_vector(x, rate, t0, unit=UNIT):
    """t0 から SPAN 秒の、単位ごとの線の大きさ（最大に対する dB、FLOOR_DB で切る）。折り返した位置が比べる帯の外の単位は NaN。
    unit が 220Hz 以外（ブロック 4 以外）のときは、FMAX_HZ までの単位を並べる"""
    units = UNITS if unit == UNIT else range(1, int(FMAX_HZ // unit) + 1)
    # ブロック 2 の低い線は、台の低域の特性で実チップが模型より小さい（150Hz より下で中央値 1.7dB、150〜300Hz で 0.4dB。300Hz より上は
    # ±0.1dB）。単位が 220Hz より小さいときだけ、300Hz より下の線を比べない
    fmin = FMIN_LOW_HZ if unit < UNIT else 60
    n = int(SUB * rate)
    m = 1 << int(np.ceil(np.log2(n * 4)))
    power = np.zeros(m // 2 + 1)
    for j in range(SUB_N):
        s = int((t0 + j * BEAT / SUB_N) * rate)
        seg = x[s:s + n]
        seg = (seg - seg.mean()) * np.hanning(n)
        power += np.abs(np.fft.rfft(seg, m)) ** 2
    spec = np.sqrt(power / SUB_N)
    f = np.arange(len(spec)) * rate / m
    out = []
    for u in units:
        fa = folded(u * unit)
        if fa < fmin or fa > min(FMAX_HZ, rate / 2 - 500):
            out.append(math.nan)
            continue
        sel = (f > fa - MATCH_HZ) & (f < fa + MATCH_HZ)
        out.append(float(spec[sel].max()))
    v = np.array(out)
    v = 20 * np.log10(v / np.nanmax(v) + 1e-12)
    return np.maximum(v, FLOOR_DB)


def distance(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b) & ((a > FLOOR_DB) | (b > FLOOR_DB))
    return float(np.mean((a[ok] - b[ok]) ** 2)) if ok.any() else math.inf


def song_vectors(engine, combos, block=BLOCK, mksl=0):
    """combos [(c, m, fb, dm, dc, tl)] のユーザー音色を 1 本の曲で順に描き、線の大きさを同じ順で返す。block・mksl はブロックと
    モジュレータの KSL。7 つ目の値があればモジュレータの AR（0 で減衰の値が 0x7F のまま黙る）"""
    key = (block << 1) | (FNUM >> 8)
    w = vgm.Writer("YM2413", 3579545)
    w.write(0x0F, 0x02)
    w.write(0x10, FNUM & 0xFF)
    w.write(0x30, 0x00)
    starts = []
    t = 0
    for c, m, fb, dm, dc, tl, *mar in combos:
        p = dict(HOLD_BASE, **{"C.ML": c, "M.ML": m, "M.FB": fb, "M.DM": dm, "C.DC": dc, "M.TL": tl, "M.KSL": mksl})
        if mar:
            p["M.AR"] = mar[0]
        for i, v in enumerate(op.encode(p)):
            w.write(i, v)
        w.write(0x20, 0x10 | key)
        starts.append(t)
        w.wait(round(NOTE * R))
        w.write(0x20, key)
        w.wait(round(GAP * R))
        t += round((NOTE + GAP) * R)
    song = vgm.read(w.to_bytes(), "YM2413")
    rate, left, _ = vgm2wav.render(song, engine, "OPLL", rate=RATE)
    x = np.array(left, dtype=float)
    return [line_vector(x, rate, s / R + MEASURE, unit_of(block)) for s in starts]


_pool = None


def render_grid(engine, pairs, fbs=range(8), tls=range(64), block=BLOCK, mksl=0, dms=(0, 1), dcs=(0, 1)):
    """組ごとに FB・DM・DC・TL を振ったユーザー音色を描き、{(c, m, fb, dm, dc, tl): 線の大きさ}。WORKERS 本の曲に分けて、別々の
    プロセスで描く（分け方で線が変わらないことは 確かめた）"""
    global _pool
    combos = [(c, m, fb, dm, dc, tl) for c, m in pairs for fb in fbs for dm in dms for dc in dcs for tl in tls]
    n = max(1, min(WORKERS, len(combos) // CHUNK_MIN))
    if n == 1:
        return dict(zip(combos, song_vectors(engine, combos, block, mksl)))
    if _pool is None:
        from concurrent.futures import ProcessPoolExecutor
        _pool = ProcessPoolExecutor(WORKERS)
    size = -(-len(combos) // n)
    parts = [combos[i:i + size] for i in range(0, len(combos), size)]
    vecs = [v for part in _pool.map(song_vectors, [engine] * len(parts), parts, [block] * len(parts), [mksl] * len(parts)) for v in part]
    return dict(zip(combos, vecs))


def silent_error(engine, v, c, dc):
    """窓の線 v と、モジュレータが黙った音（AR 0・TL 63。キャリアの MULT c・DC dc）の誤差"""
    return distance(v, song_vectors(engine, [(c, 1, 0, 0, dc, 63, 0)])[0])


def fit_vectors(vecs, engine, log):
    """窓ごとの線の大きさ vecs から組を選ぶ。全部の倍率の組を粗い格子で描いて上位 TOP_PAIRS 組に絞り、その組の全部の格子（TL は 1 段
    刻み）を描く。線の位置で組を絞る形は、24.9kHz より上の線が格子の上に折り返って最大公約数と出うる位置を崩し、正しい組を落とした。
    TL を粗く刻んで勝者のまわりだけを細かく描く形は、線の多い音で TL が 1 段ずれると誤差が 10〜190 に跳ねるので、正解に届かなかった"""
    pairs = [(c, m) for c in MULTS for m in MULTS]
    coarse = render_grid(engine, pairs, fbs=COARSE_FB, tls=COARSE_TL)
    best_by_pair = {}
    for cb, g in coarse.items():
        d = min(distance(v, g) for v in vecs)
        best_by_pair[cb[:2]] = min(best_by_pair.get(cb[:2], math.inf), d)
    pairs = sorted(best_by_pair, key=best_by_pair.get)[:TOP_PAIRS]
    log(f"    coarse pass kept {pairs}")
    grid = render_grid(engine, pairs)
    results = []
    for v in vecs:
        scores = sorted(((distance(v, g), cb) for cb, g in grid.items()), key=lambda s: s[0])
        best_e, best = scores[0]
        nxt = next((s for s in scores if s[1][:5] != best[:5]), (math.inf, None))
        fit = best_e <= FIT_MAX
        # 側帯が床の下にあると、どのモジュレータの MULT・FB・DM でも同じ線になる。全部の格子を描くのは上位 TOP_PAIRS 組だけなので、
        # 同点の組が集合に入らず、組が 1 つに決まって見える（内蔵音色 2 で、窓ごとに (1, 3) と (1, 2) に割れた）。モジュレータの
        # 黙った音（キャリアだけの音）が TIE の内で合えば、モジュレータの値は決まらないとする。比べ相手を TL 63 の音にすると、実効の TL が
        # 天井の近くにあるモジュレータ（YM2413B の 12）は TL 63 でも同じ側帯を出して合い、見えているのに決まらないとされた
        c, m, _, _, dc, _ = best
        e_silent = silent_error(engine, v, c, dc)
        unseen = e_silent <= best_e + TIE
        results.append({"best": best, "error": best_e, "next": nxt[1], "next_error": nxt[0], "fit": fit, "error_silent": e_silent,
                        "mod_unseen": unseen, "top": [[list(cb), e] for e, cb in scores[:KEEP]]})
        log(f"      window: (car MULT, mod MULT, FB, DM, DC, TL) = {best} error {best_e:.2f}; next other {nxt[1]} {nxt[0]:.2f}"
            + ("" if fit else " -> no candidate fits")
            + (f"; modulator not seen (silent modulator gives {e_silent:.2f}): mod MULT, FB, DM, TL undecided" if unseen else ""))
        log(f"        within {TIE}: " + near_text(results[-1]["top"]))
    return results


def near_sets(top, tie=None):
    """最良から tie 以内の候補の、値ごとの集合。一覧が tie の内で切れていれば None"""
    tie = TIE if tie is None else tie
    best = top[0][1]
    near = [cb for cb, e in top if e <= best + tie]
    if len(near) == len(top):
        return None
    return [sorted({tuple(cb[:2]) for cb in near})] + [sorted({cb[i] for cb in near}) for i in range(2, 6)]


def near_text(top, tie=None):
    s = near_sets(top, tie)
    if s is None:
        return "list cut inside the margin"
    return " ".join(f"{name} {vals}" for name, vals in zip(["MULT", "FB", "DM", "DC", "TL"], s))


def note_start(x, rate, patch):
    found = np.array(hwcheck.find_onsets(x, rate)) / rate
    plan = romrec.notes()
    offset = found[0] - plan[0][2]
    for k, block, on, off in plan:
        if k == patch and block == 4 and off - on > 2:
            t0 = on + offset
            near = found[np.abs(found - t0) < 0.05]
            return float(near[0]) if len(near) else t0
    raise ValueError(patch)


HW_HOLD, HW_GAP, HW_LEAD = 0.6, 0.4, 0.5
HW_WINDOWS = [MEASURE, 0.25]


def hw_song(truths, hold=HW_HOLD):
    """乱数の正解を ch0 で 1 つずつ鳴らす曲（音量 0。録音の間は TEST の b1 で LFO を止める）"""
    key = (BLOCK << 1) | (FNUM >> 8)
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, FNUM & 0xFF), (0, 0x30, 0x00)]
    t = HW_LEAD
    for p in truths:
        pre = round((t - 0.1) * R)
        ev += [(pre, i, v) for i, v in enumerate(op.encode(p))]
        ev += [(round(t * R), 0x20, 0x10 | key), (round((t + hold) * R), 0x20, key)]
        t += hold + HW_GAP
    ev.append((round(t * R), 0x0F, 0x00))
    ev.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", 3579545)
    for tt, reg, val in ev:
        w.wait(tt - w.time)
        w.write(reg, val)
    w.wait(round(t * R) - w.time)
    return w


ROM_HOLD, ROM_GAP = 3.0, 1.0
ROM_WINDOWS = [0.5, 0.8, 1.5, 2.5]


def rom_song(patches, hold=ROM_HOLD):
    """内蔵音色を ch0 で 1 つずつ鳴らす曲（ブロック 4・F-Num 290、音量 0）。TEST の b1 を立てたまま鳴らし、AM・VIB を止める。
    描く候補のユーザー音色にも AM・VIB が無いので、LFO の揺れで線がにじまない"""
    key = (BLOCK << 1) | (FNUM >> 8)
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, FNUM & 0xFF), (0, 0x20, key)]
    t = HW_LEAD
    for k in patches:
        ev += [(round((t - 0.1) * R), 0x30, k << 4), (round(t * R), 0x20, 0x10 | key), (round((t + hold) * R), 0x20, key)]
        t += hold + ROM_GAP
    ev.append((round(t * R), 0x0F, 0x00))
    ev.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", 3579545)
    for tt, reg, val in ev:
        w.wait(tt - w.time)
        w.write(reg, val)
    w.wait(round(t * R) - w.time)
    return w


# キーオンを通さずに内蔵音色を鳴らす下ごしらえの音。F-Num 0 で鳴らしている間は位相が 0 のまま進まず（キーオンで 0 に戻る。模型）、
# 替えた時刻からキーオンと同じ線になる。両方の演算子を AR 3 でアタックの途中（0.1 秒に −21dB、0.2 秒に −6dB。模型）に置く。持続の段で替えると、
# EGT 0 で RR の速い音色はすぐ 0x7F に着いて黙った（b0fit の模型の答え合わせ b0m2）。アタックの途中なら、替えた後は内蔵音色の AR でアタックを
# 続け、AR 0（キーオンでは 0x7F に沈んで上がらない）ならその大きさで止まる
SWITCH_PRIMER = dict(HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 0, "C.AR": 3, "M.AR": 3})


def rom_switch_song(patches, prime, hold=ROM_HOLD, primer_ar=None, primer_msl=None, blocks=(BLOCK,), gap=ROM_GAP, primer_csl=None,
                   primer_same_block=False, primer_extra=None):
    """rom_song と同じく内蔵音色を ch0 で鳴らすが、キーオンを通さない。SWITCH_PRIMER を F-Num 0 でキーオンし、prime 秒後に内蔵音色へ
    替えるのと同時に F-Num を戻す。primer_ar (C.AR, M.AR) で下ごしらえの AR を替える。primer_msl があれば、下ごしらえのモジュレータを
    AR 15・DR 15・SL primer_msl で持続の段（EGT 1）に、キャリアを AR 15 で最大に置く（替えた後は内蔵音色の EGT・RR だけが効く）。
    primer_csl があれば、キャリアも DR 15・SL primer_csl で持続の段に置く。primer_extra は、それらの後に下ごしらえへ上書きする値。
    音の順は patches の順で、その中が blocks の順（voice_song と同じ）。(曲, 替えた時刻の並び)"""
    key0 = (BLOCK << 1) | (FNUM >> 8)
    p = SWITCH_PRIMER if primer_ar is None else dict(SWITCH_PRIMER, **{"C.AR": primer_ar[0], "M.AR": primer_ar[1]})
    if primer_msl is not None:
        p = dict(p, **{"C.AR": 15, "M.AR": 15, "M.DR": 15, "M.SL": primer_msl, "M.EG": 1})
    # キャリアを最大で持続の段に置くと、キャリアが止まる音色は 0dB で鳴り続け、実チップの出口の歪みの線が床の上に出て、ブロック 2 で
    # 窓が合わなかった（YMF281 の 8、誤差 6〜7。主な線は候補と同じ大きさ）
    if primer_csl is not None:
        p = dict(p, **{"C.AR": 15, "C.DR": 15, "C.SL": primer_csl, "C.EG": 1})
    primer = op.encode(dict(p, **(primer_extra or {})))
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, FNUM & 0xFF), (0, 0x20, key0)]
    t = HW_LEAD
    nominal = []
    for k in patches:
        for blk in blocks:
            key = (blk << 1) | (FNUM >> 8)
            # 下ごしらえをいつもブロック 4 で鳴らすと、アタックの途中で止める形でも止まる大きさがブロックによらない（下ごしらえの速さの KSR の分が
            # ブロック 4 の分になる）。ブロックは替える時刻に書く
            pkey = key0 if primer_same_block else key
            pre = round((t - 0.1) * R)
            ev += [(pre, i, b) for i, b in enumerate(primer)] + [(pre, 0x30, 0x00), (pre, 0x10, 0x00), (pre, 0x20, pkey & ~1)]
            ev.append((round(t * R), 0x20, 0x10 | (pkey & ~1)))
            sw = round((t + prime) * R)
            ev += [(sw, 0x30, k << 4), (sw, 0x10, FNUM & 0xFF), (sw, 0x20, 0x10 | key), (round((t + prime + hold) * R), 0x20, key)]
            nominal.append(t + prime)
            t += prime + hold + gap
    ev.append((round(t * R), 0x0F, 0x00))
    return write_events(ev, t), nominal


KSL_BLOCKS = [2, 4, 6]
KSL_HOLD = 1.0


def voice_song(voices, hold, gap, blocks=KSL_BLOCKS):
    """voices の各音（int は内蔵音色の番号、dict はユーザー音色の値）を、blocks のブロックで順に鳴らす曲（ch0、F-Num 290、音量 0、
    TEST の b1 を立てたまま）。音の順は voices の順で、その中が blocks の順"""
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, FNUM & 0xFF)]
    t = HW_LEAD
    for v in voices:
        for b in blocks:
            key = (b << 1) | (FNUM >> 8)
            pre = round((t - 0.1) * R)
            if isinstance(v, dict):
                ev += [(pre, i, val) for i, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
            else:
                ev += [(pre, 0x30, v << 4)]
            ev += [(pre, 0x20, key), (round(t * R), 0x20, 0x10 | key), (round((t + hold) * R), 0x20, key)]
            t += hold + gap
    ev.append((round(t * R), 0x0F, 0x00))
    ev.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", 3579545)
    for tt, reg, val in ev:
        w.wait(tt - w.time)
        w.write(reg, val)
    w.wait(round(t * R) - w.time)
    return w


def ksl_truth(seed, k):
    """KSL の当てはめの確かめに使う乱数のユーザー音色。エンベロープは平ら。TL は側帯が見える 8〜48"""
    rng = random.Random(f"modksl-{seed}-{k}")
    return dict(HOLD_BASE, **{"C.ML": rng.choice(MULTS), "M.ML": rng.choice(MULTS), "M.FB": rng.randrange(8), "M.DM": rng.randrange(2),
                              "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 49), "M.KSL": rng.randrange(4)})


def ksl_fit(vecs_by_block, engine, pair, fbs, dms, dcs, log):
    """vecs_by_block {ブロック: {窓の時刻: 線の大きさ}} から、モジュレータの KSL を選ぶ。KSL ごとに、そのブロック・その KSL で描いた
    候補で最良の TL と TIE の内の TL の集合を出す。正しい KSL なら、KSL を除いた TL は同じ時刻の窓でブロックによらず同じになるので、
    全部のブロックで合い（FIT_MAX 以内）、TL の集合が重なる KSL を返す"""
    table = {}
    for kappa in range(4):
        for b, vecs in vecs_by_block.items():
            grid = render_grid(engine, [pair], fbs=fbs, block=b, mksl=kappa, dms=dms, dcs=dcs)
            for a, v in vecs.items():
                scores = sorted(((distance(v, g), cb) for cb, g in grid.items()), key=lambda s: s[0])
                e0 = scores[0][0]
                table[(kappa, b, a)] = (e0, scores[0][1][5], sorted({cb[5] for e, cb in scores if e <= e0 + TIE}))
    times = sorted(set.intersection(*[set(v) for v in vecs_by_block.values()]))
    result = {}
    for a in times:
        ok = []
        for kappa in range(4):
            rows = [table[(kappa, b, a)] for b in vecs_by_block]
            fits = all(r[0] <= FIT_MAX for r in rows)
            common = set.intersection(*[set(r[2]) for r in rows])
            log(f"      window {a} s, KSL {kappa}: " + "; ".join(f"block {b} TL {r[1]} {r[2]} err {r[0]:.2f}" for b, r in zip(vecs_by_block, rows))
                + f" -> common TL {sorted(common)}" + ("" if fits else " (a block does not fit)"))
            if fits and common:
                ok.append(kappa)
        result[a] = ok
        log(f"    window {a} s: KSL consistent with all blocks: {ok}")
    return result, [[k[0], k[1], k[2], v[0], v[1], v[2]] for k, v in table.items()]


KSL_TL0_TOL = 2.0   # 隣の KSL は、ブロック 4・6 だけでも時刻 0 の TL がブロックの間で 4 段以上開く（YM2413B の 15）


def ksl_extrapolate(table, log, tol=KSL_TL0_TOL):
    """持続の段で下がり続けるモジュレータの KSL（キーオンを通さない 5 段）。ksl_fit の表の、KSL・ブロックごとの最良の TL を、窓の真ん中の
    時刻（始まり + SPAN / 2。線の大きさは窓の平均）に対して直線で当て、時刻 0 の TL を出す。下ごしらえの深さはどのブロックでも同じなので、正しい
    KSL なら時刻 0 の TL がブロックによらずそろう（下がる速さが KSR でブロックごとに違っても）。どの KSL でも窓が合わないブロック（線が比べない
    帯に集まるブロック 2 など）は使わない。格子の端（TL 0・63）に着いた窓は直線から外す。窓ごとの TIE の内の TL の集合も同じ傾きで時刻 0 に戻し、
    ブロックごとに区間の共通部分を取る（最良の 1 点だけで比べると、ほとんど決めない窓（集合が 21〜63 など）でずれて、対照の YMF281 の 8 を落とした）。
    天井（63）に着いた集合は上を開く。2 つ以上のブロックの区間が tol の内で重なる KSL を返す"""
    rows = {}
    for kappa, b, a, e0, tl, tls in table:
        rows.setdefault((kappa, b), []).append((a + SPAN / 2, tl, e0, tls))
    blocks = sorted({b for _, b in rows})
    bad = {b for b in blocks if all(any(p[2] > FIT_MAX for p in rows[(k, b)]) for k in range(4))}
    out = {}
    for kappa in range(4):
        spans, ceiling = {}, False
        for b in blocks:
            if b in bad:
                continue
            pts = [p for p in rows[(kappa, b)] if 0 < p[1] < 63]
            if not any(p[2] > FIT_MAX for p in rows[(kappa, b)]) and len(pts) < 2 and any(p[1] >= 63 for p in rows[(kappa, b)]):
                # 天井（63）に張りついたブロックは、この KSL を否定も肯定もしない（傾きが取れず、時刻 0 の TL の下の端も分からない）
                ceiling = True
                continue
            if any(p[2] > FIT_MAX for p in rows[(kappa, b)]) or len(pts) < 2:
                spans = None
                break
            slope, icpt = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
            lo = max(min(p[3]) - slope * p[0] for p in rows[(kappa, b)])
            hi = min((max(p[3]) if max(p[3]) < 63 else math.inf) - slope * p[0] for p in rows[(kappa, b)])
            spans[b] = (float(icpt), float(slope), float(lo), float(hi))
        if spans is None or (len(spans) < 2 and not ceiling):
            out[kappa] = None
            log(f"      KSL {kappa}: a block does not fit or has fewer than 2 windows")
            continue
        # 天井で上を開いた区間はどの KSL とも重なるので、上の閉じたブロックが 2 つ以上あるときだけ決める（どのブロックも天井に張りついた
        # 対照の YMF281 の 1（KSL 0）で、KSL 1〜3 を出した）
        bounded = [v for v in spans.values() if math.isfinite(v[3])]
        gap = (max(v[2] for v in spans.values()) - min(v[3] for v in bounded)) if bounded else -math.inf
        if len(bounded) < 2 or ceiling:
            # 比べられない KSL は否定もされていない。残った区間が重なれば「あり得る」とし、ほかの KSL を決めない（YMF281 の 12 で、天井に
            # 張りついた KSL 0 を落として KSL 1 を出した）
            out[kappa] = {"blocks": {str(b): v for b, v in spans.items()}, "gap": gap, "ok": False, "possible": gap <= tol}
            log(f"      KSL {kappa}: fewer than 2 blocks below the TL ceiling" + (" (not ruled out)" if gap <= tol else ""))
            continue
        out[kappa] = {"blocks": {str(b): v for b, v in spans.items()}, "gap": gap, "ok": gap <= tol}
        log(f"      KSL {kappa}: " + "; ".join(f"block {b} TL at 0 s {v[0]:.1f} [{v[2]:.1f}, {v[3]:.1f}] (slope {v[1]:.1f} TL/s)"
                                             for b, v in spans.items()) + f" -> gap {gap:.1f}" + (" (within)" if gap <= tol else ""))
    ok = [k for k, v in out.items() if v and v["ok"]]
    open_ = [k for k, v in out.items() if v and v.get("possible")]
    if ok and open_:
        log(f"    KSL {ok} fit, but KSL {open_} cannot be ruled out; not decided")
        ok = []
    log(f"    extrapolated KSL: {ok}" + (f" (blocks left out: {sorted(bad)})" if bad else ""))
    return ok, out


TL_STARTS = ROM_WINDOWS[:3]
TL_TS = [a + SPAN / 2 for a in TL_STARTS]     # 切り替えの時刻は、切り替えない音の窓の真ん中（エンベロープが窓の中で減っていても、平均に合う）
TL_HOLD, TL_GAP = 2.7, 1.0
# 止まった減衰が 0.375dB（エンベロープの 1 段）の奇数倍だと、TL（0.75dB 刻み）の候補では描けず、線の多い音は合わない（模型で、切り替えの
# 時刻を 5ms ずつ振ると、誤差 0.1〜0.5 と 22〜41 が交互に出た）。1 つの時刻につき少しずらした切り替えを並べ、合った音の L を合わせる
TL_OFFSETS = [0.0, 0.007, 0.014]


def tl_truth(seed, k):
    """TL の当てはめの確かめに使う乱数のユーザー音色。モジュレータは減衰する（DR・SL・KSR・KSL も乱数）。キャリアは平ら"""
    rng = random.Random(f"modtl-{seed}-{k}")
    return dict(HOLD_BASE, **{"C.ML": rng.choice(MULTS), "M.ML": rng.choice(MULTS), "M.FB": rng.randrange(8), "M.DM": rng.randrange(2),
                              "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 41), "M.KSL": rng.randrange(4), "M.DR": rng.randrange(1, 8),
                              "M.SL": rng.randrange(0, 11), "M.KR": rng.randrange(2)})


def probe_patch(pair, fb, dm, dc):
    """切り替えた後の音色。モジュレータは TL 0・KSL 0・DR 0（エンベロープはその時点の減衰で止まる）。キャリアも DR 0 で止まる"""
    return dict(HOLD_BASE, **{"C.ML": pair[0], "M.ML": pair[1], "M.FB": fb, "M.DM": dm, "C.DC": dc, "M.TL": 0})


def switch_song(voices, probes, hold=TL_HOLD, gap=TL_GAP):
    """音ごとに、切り替えない 1 音と、TL_TS の各時刻で probes の音色に切り替える音を、ブロック 4 で鳴らす（TEST の b1 を立てたまま）。
    voices が int（内蔵音色）なら 0x30 を 0 に書いてユーザー音色に、dict（ユーザー音色）ならユーザー音色のレジスタを書き換えて切り替える"""
    key = (BLOCK << 1) | (FNUM >> 8)
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, FNUM & 0xFF), (0, 0x20, key)]
    t = HW_LEAD
    for v, p in zip(voices, probes):
        for ts in [None] + [ts + o for ts in TL_TS for o in TL_OFFSETS]:
            pre = round((t - 0.1) * R)
            if isinstance(v, dict):
                ev += [(pre, i, val) for i, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
            else:
                ev += [(pre, i, val) for i, val in enumerate(op.encode(p))] + [(pre, 0x30, v << 4)]
            ev += [(round(t * R), 0x20, 0x10 | key), (round((t + hold) * R), 0x20, key)]
            if ts is not None:
                at = round((t + ts) * R)
                ev += [(at, i, val) for i, val in enumerate(op.encode(p))] if isinstance(v, dict) else [(at, 0x30, 0x00)]
            t += hold + gap
    ev.append((round(t * R), 0x0F, 0x00))
    ev.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", 3579545)
    for tt, reg, val in ev:
        w.wait(tt - w.time)
        w.write(reg, val)
    w.wait(round(t * R) - w.time)
    return w


def tl_fit(x, rate, notes, engine, pair, fbs, dms, dc, mksl, probe, log):
    """notes は [切り替えない音, TL_TS の各時刻で切り替えた音]。切り替えない音の窓（TL_STARTS）で、KSL を mksl にして描いた候補から
    KSL を除いた実効の TL の集合を、切り替えた音の切り替え後の窓で、探り音色の候補から減衰 L の集合を出し、音色の TL の集合（差）を
    時刻ごとに出して共通部分を返す"""
    plain = notes[0]
    before = render_grid(engine, [pair], fbs=fbs, block=BLOCK, mksl=mksl, dms=dms, dcs=[dc])
    after = render_grid(engine, [pair], fbs=[probe["M.FB"]], block=BLOCK, mksl=0, dms=[probe["M.DM"]], dcs=[dc])
    common, rows = None, []
    n_off = len(TL_OFFSETS)
    for j, (a, ts) in enumerate(zip(TL_STARTS, TL_TS)):
        if plain is None or plain[0] + a + SPAN > plain[1] - 0.01:
            log(f"      switch at {ts:.3f} s: the plain note is missing or too short")
            continue
        vb = line_vector(x, rate, plain[0] + a)
        sb = sorted(((distance(vb, g), cb) for cb, g in before.items()), key=lambda s: s[0])
        tb = sorted({cb[5] for e, cb in sb if e <= sb[0][0] + TIE})
        la, errs = set(), []
        for o, note in zip(TL_OFFSETS, notes[1 + j * n_off:1 + (j + 1) * n_off]):
            if note is None or note[0] + ts + o + 0.05 + SPAN > note[1] - 0.01:
                errs.append(None)
                continue
            va = line_vector(x, rate, note[0] + ts + o + 0.05)
            sa = sorted(((distance(va, g), cb) for cb, g in after.items()), key=lambda s: s[0])
            errs.append(round(sa[0][0], 2))
            if sa[0][0] <= FIT_MAX:
                la |= {cb[5] for e, cb in sa if e <= sa[0][0] + TIE}
        la = sorted(la)
        # 切り替える前の集合が TL の上限 63 を含むなら、実効の TL は 63 を越えうる（モジュレータがほとんど見えず、上限に張り付く）。
        # 63 ちょうどとして差を取ると、実チップの乱数の正解 3 個で集合が正解を外した。上を開いて差を取る
        tb_open = list(range(min(tb), 127)) if 63 in tb else tb
        tl = sorted({p - q for p in tb_open for q in la if 0 <= p - q <= 63})
        fit = sb[0][0] <= FIT_MAX and bool(la)
        log(f"      switch at {ts:.3f} s: before (window {a} s) TL {tb} err {sb[0][0]:.2f}; after L {la} (errors by offset {errs}) -> TL {tl}"
            + ("" if fit else " (does not fit)"))
        rows.append({"ts": ts, "before": tb, "before_err": sb[0][0], "after": la, "after_errs": errs, "tl": tl, "fit": fit})
        if fit:
            common = set(tl) if common is None else common & set(tl)
    log(f"    TL common to the switch times: {sorted(common) if common is not None else None}")
    return (sorted(common) if common is not None else None), rows


EG_TS = [0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 0.9, 1.2, 1.5]
EG_BLOCKS = [2, 4, 6]
EG_TAIL, EG_GAP = 0.42, 0.4      # 音は切り替えの後 EG_TAIL 秒（窓 0.05 + SPAN が入る）まで鳴らす。早い時刻の音は短い
RATE_HOLD = 4.0
RATE_TOP, RATE_BOTTOM = 1.0, 30.0


def eg_probe(pair, fb, dm, dc):
    """エンベロープを読む探り音色。probe_patch に加えてモジュレータを AR 0 にし、アタックの途中で切り替えてもその場で止める
    （AR 15 だとアタックが一気に終わり、L = 0 と読む）"""
    return dict(probe_patch(pair, fb, dm, dc), **{"M.AR": 0})


def eg_truth(seed, k):
    """モジュレータのエンベロープの当てはめの確かめに使う乱数のユーザー音色（EGT 1。AR 8〜15・DR 1〜10・SL 0〜12・KSR）"""
    rng = random.Random(f"modeg-{seed}-{k}")
    return dict(HOLD_BASE, **{"C.ML": rng.choice(MULTS), "M.ML": rng.choice(MULTS), "M.FB": rng.randrange(8), "M.DM": rng.randrange(2),
                              "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 33), "M.AR": rng.randrange(8, 16),
                              "M.DR": rng.randrange(1, 11), "M.SL": rng.randrange(0, 13), "M.KR": rng.randrange(2)})


def write_events(ev, t_end):
    ev.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", 3579545)
    for tt, reg, val in ev:
        w.wait(tt - w.time)
        w.write(reg, val)
    w.wait(round(t_end * R) - w.time)
    return w


def eg_song(voices, probes, blocks=EG_BLOCKS, ts_list=EG_TS):
    """音ごと・ブロックごとに、EG_TS の各時刻で探り音色に切り替える音を鳴らす（TEST の b1 を立てたまま）。切り替え方は switch_song と同じ。
    (曲, 予定の音の頭の秒の並び) を返す"""
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, FNUM & 0xFF)]
    t = HW_LEAD
    nominal = []
    for v, p in zip(voices, probes):
        for b in blocks:
            key = (b << 1) | (FNUM >> 8)
            for ts in ts_list:
                pre = round((t - 0.1) * R)
                if isinstance(v, dict):
                    ev += [(pre, i, val) for i, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
                else:
                    ev += [(pre, i, val) for i, val in enumerate(op.encode(p))] + [(pre, 0x30, v << 4)]
                hold = ts + EG_TAIL
                ev += [(pre, 0x20, key), (round(t * R), 0x20, 0x10 | key), (round((t + hold) * R), 0x20, key)]
                at = round((t + ts) * R)
                ev += [(at, i, val) for i, val in enumerate(op.encode(p))] if isinstance(v, dict) else [(at, 0x30, 0x00)]
                nominal.append(t)
                t += hold + EG_GAP
    ev.append((round(t * R), 0x0F, 0x00))
    return write_events(ev, t), nominal


def eg_measure(x, rate, notes, after, block, ts_list=EG_TS):
    """1 つのブロックの EG_TS の音から、時刻ごとの減衰 L の集合（TIE の内の TL）を返す。{時刻: (L の集合, 誤差)}。合わない音は空の集合"""
    out = {}
    for ts, note in zip(ts_list, notes):
        if note is None or note[0] + ts + 0.05 + SPAN > note[1] - 0.005:
            out[ts] = ([], None)
            continue
        va = line_vector(x, rate, note[0] + ts + 0.05, unit_of(block))
        sa = sorted(((distance(va, g), cb) for cb, g in after.items()), key=lambda s: s[0])
        la = sorted({cb[5] for e, cb in sa if e <= sa[0][0] + TIE}) if sa[0][0] <= FIT_MAX else []
        out[ts] = (la, round(sa[0][0], 2))
    return out


def eg_after(engine, probe, block):
    """探り音色の候補（TL を振ったもの）"""
    return render_grid(engine, [(probe["C.ML"], probe["M.ML"])], fbs=[probe["M.FB"]], block=block, dms=[probe["M.DM"]], dcs=[probe["C.DC"]])


def decay_shape(curve):
    """L(t) の並びから、止まった高さ（最後の 3 時刻が ±1 の内なら、その中央値。そうでなければ None）と、減衰の傾き（TL/秒。L が 2 段から
    止まった高さ − 2 段の間の点の直線の傾き）と、減衰の始まり（直線が L = 0 になる時刻）と、見えた L の最大を返す"""
    pts = [(ts, float(np.mean(curve[ts][0]))) for ts in sorted(curve) if curve[ts][0]]
    if len(pts) < 3:
        return None, None, None, None
    # アタックの途中の点（L が最小になる前）を捨てる。AR 8 の正解で、0.01 秒の L 14 が減衰の直線に混ざった。最小が並ぶときは最後の位置で
    # 切る（内蔵音色 14 のブロック 6 で、0.01 秒の 0 と 0.035 秒の 0 の間の 0.02 秒に外れた 62 があり、L の最大と取った）
    head = [v for _, v in pts[:len(pts) // 2 + 1]]
    i_min = max(i for i, v in enumerate(head) if v == min(head))
    pts = pts[i_min:]
    # 見えた L の最大は、止まらない音の SL の下限に使う。外れた 1 点で決めないよう、最後の点とその前の点の小さい方を取る
    lmax = min(pts[-1][1], pts[-2][1]) if len(pts) >= 2 else pts[-1][1]
    # 止まった所は最後の 2 点で見る（3 点で見ると、遅い減衰で止まった後の点が直線に混ざった）
    plateau = pts[-1][1] if len(pts) >= 2 and abs(pts[-1][1] - pts[-2][1]) <= 1.0 and pts[-1][1] >= lmax - 1 else None
    top = plateau if plateau is not None else lmax + 3
    mid = [(t, v) for t, v in pts if 1 <= v <= top - 2]
    if len(mid) >= 2:
        k, c = np.polyfit([t for t, _ in mid], [v for _, v in mid], 1)
        return plateau, float(k), (float(-c / k) if k > 0 else None), lmax
    # 減衰の点が足りない（速すぎて次の時刻には止まっている）ときは、止まった最初の点までの傾きを下限として負の値で返す
    if plateau is not None:
        first = next(t for t, v in pts if v >= plateau - 1)
        before = [(t, v) for t, v in pts if t < first]
        t0, v0 = before[-1] if before else (0.0, 0.0)
        return plateau, -float((plateau - v0) / (first - t0)), None, lmax
    return plateau, None, None, lmax


def rate_song(cases):
    """キャリアだけの音（モジュレータは AR 0・TL 63）を、cases [(DR, KSR, ブロック)] の順に RATE_HOLD 秒ずつ鳴らす（AR 15・SL 15・EGT 1）"""
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, FNUM & 0xFF), (0, 0x30, 0x00)]
    t = HW_LEAD
    starts = []
    for dr, kr, b in cases:
        p = dict(HOLD_BASE, **{"M.AR": 0, "M.TL": 63, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "C.ML": 1, "C.DR": dr, "C.SL": 15,
                               "C.KR": kr})
        key = (b << 1) | (FNUM >> 8)
        pre = round((t - 0.1) * R)
        ev += [(pre, i, val) for i, val in enumerate(op.encode(p))] + [(pre, 0x20, key)]
        ev += [(round(t * R), 0x20, 0x10 | key), (round((t + RATE_HOLD) * R), 0x20, key)]
        starts.append(t)
        t += RATE_HOLD + 0.3
    return write_events(ev, t), starts


def rate_slopes(engine, cases):
    """cases [(DR, KSR, ブロック)] のキャリアの減衰の傾き（dB/秒）を模型で測る。RATE_TOP〜RATE_BOTTOM dB（RATE_HOLD 秒の内）を直線に当てる。
    エンベロープの回路はキャリアとモジュレータで同じなので、モジュレータの DR・KSR の読みに使う"""
    import egshape as eg
    song, starts = rate_song(cases)
    rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), engine, "OPLL", rate=RATE)
    x = np.array(left, dtype=float)
    out = []
    for (dr, kr, b), s in zip(cases, starts):
        f = 440 * 2 ** (b - BLOCK)
        t, amp = eg.lockin(x, rate, f, s + 0.002, s + RATE_HOLD, 2 / f, 1 / f)
        db = 20 * np.log10(amp / amp[:20].max() + 1e-12)
        sel = (db < -RATE_TOP) & (db > -RATE_BOTTOM)
        out.append(float(np.polyfit(t[sel], db[sel], 1)[0]) if sel.sum() > 5 else None)
    return out


def rate_table(engine, cache):
    """(DR 1〜15, KSR, ブロック 2・4・6) ごとの減衰の傾き（dB/秒、負）。cache の JSON があれば読む"""
    cache = Path(cache)
    if cache.exists():
        return {tuple(k): v for k, v in json.loads(cache.read_text(encoding="utf-8"))}
    cases = [(dr, kr, b) for dr in range(1, 16) for kr in (0, 1) for b in EG_BLOCKS]
    global _pool
    if _pool is None:
        from concurrent.futures import ProcessPoolExecutor
        _pool = ProcessPoolExecutor(WORKERS)
    parts = [cases[i::WORKERS] for i in range(WORKERS)]
    res = {}
    for part, slopes in zip(parts, _pool.map(rate_slopes, [engine] * len(parts), parts)):
        res.update(dict(zip(part, slopes)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([[list(k), v] for k, v in res.items()]), encoding="utf-8")
    return res


def eg_decide(shapes, table, log):
    """ブロックごとの (止まった高さ, 傾き TL/秒, 始まり, L の最大) から、SL と (DR, KSR) の候補を出す。SL は止まった高さ ÷ 4（SL は 3dB =
    TL の 4 段ごと）。止まらなければ「L の最大 ÷ 4 以上」。傾きは dB/秒（TL の 0.75dB）にして、表の傾きとの比の log2 がブロックごとに
    ±RATE_TOL の内に入る (DR, KSR) を残す"""
    plateaus = [s[0] for s in shapes.values() if s[0] is not None]
    lmaxes = [s[3] for s in shapes.values() if s[3] is not None]
    if plateaus:
        l_end = float(np.median(plateaus))
        sl = sorted({round(l_end / 4)} | ({int(l_end // 4), int(l_end // 4) + 1} if abs(l_end / 4 - round(l_end / 4)) > 0.2 else set()))
    elif lmaxes:
        sl = f">= {int(np.ceil(max(lmaxes) / 4))}"
    else:
        sl = None
    def score(blocks):
        scored = []
        for dr in range(1, 16):
            for kr in (0, 1):
                worst, n = 0.0, 0
                for b in blocks:
                    k = shapes[b][1]
                    ref = table.get((dr, kr, b))
                    if k is None or ref is None:
                        continue
                    n += 1
                    if k < 0:
                        # 下限: 表の速さが下限より遅ければ外れ
                        worst = max(worst, max(0.0, np.log2(0.75 * -k / -ref)))
                    else:
                        worst = max(worst, abs(np.log2(0.75 * k / -ref)))
                if n >= 2:
                    scored.append((worst, dr, kr))
        return sorted(scored)

    blocks = [b for b in shapes if shapes[b][1] is not None]
    scored = score(blocks)
    left_out = None
    if not scored or scored[0][0] > RATE_TOL:
        # 1 つのブロックの曲線が崩れることがある（模型の乱数の正解 7 で、ブロック 6 の傾きが 6.9 と出て、どの候補ともずれが 2 を越えた）。
        # ブロックを 1 つずつ外し、残りで許容の内に入るものがあればそれを使う
        for b in blocks:
            s = score([c for c in blocks if c != b])
            if s and s[0][0] <= RATE_TOL and (not scored or s[0][0] < scored[0][0]):
                scored, left_out = s, b
    best = scored[0][0] if scored else None
    cands = [(dr, kr) for w, dr, kr in scored if w <= max(RATE_TOL, best + RATE_TOL / 2)] if scored and best <= RATE_TOL else []
    log(f"    SL {sl}; (DR, KSR) candidates {cands} (largest rate mismatch of the best {best if best is None else round(best, 3)} in log2"
        + (f"; block {left_out} left out" if left_out else "") + ")")
    return sl, cands


RATE_TOL = 0.15     # 速さの 1 段は 2^(1/4)〜2^(1/3) 倍（log2 で 0.19〜0.32）。その半分ほど
REFINE_TS = [t for t in EG_TS if t <= 0.3]
REFINE_AR = list(range(8, 16))
# 速い減衰は 0.01 秒より前に止まり、EG_TS では点が足りない（実チップの正解の DR 10・KSR 1 で候補が 0 個）。早い時刻を密にした並び
EG_TS_FAST = [0.004, 0.006, 0.008, 0.010, 0.013, 0.016, 0.020, 0.025, 0.030, 0.040, 0.050]


def eg_truth_fast(seed, k):
    """速い減衰に寄せた乱数のユーザー音色（DR 6〜13）。ほかは eg_truth と同じ"""
    rng = random.Random(f"modegf-{seed}-{k}")
    return dict(HOLD_BASE, **{"C.ML": rng.choice(MULTS), "M.ML": rng.choice(MULTS), "M.FB": rng.randrange(8), "M.DM": rng.randrange(2),
                              "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 33), "M.AR": rng.randrange(8, 16),
                              "M.DR": rng.randrange(6, 14), "M.SL": rng.randrange(1, 13), "M.KR": rng.randrange(2)})


def eg_candidate_curves(engine, patch, probe, afters, blocks, ts_list):
    """patch（モジュレータのエンベロープを候補にしたユーザー音色）を eg_song の形で模型に描き、ブロックごとの L(t) を返す"""
    song, nominal = eg_song([patch], [probe], blocks, ts_list)
    rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), engine, "OPLL", rate=RATE)
    x = np.array(left, dtype=float)
    x = x - np.median(x)
    notes = hw_notes_at(x, rate, nominal)
    n = len(ts_list)
    return {b: eg_measure(x, rate, notes[j * n:(j + 1) * n], afters[b], b, ts_list) for j, b in enumerate(blocks)}


def eg_refine(engine, probe, observed, sls, rate_cands, log, egt=1, rrs=(0,), ts_list=None):
    """速い減衰を、候補を模型で描いて比べて詰める。候補は AR（REFINE_AR）× rate_cands の (DR, KSR) × SL（sls）× RR（rrs）。observed は
    {ブロック: {時刻: (L の集合, 誤差)}}。ts_list（無ければ REFINE_TS）の時刻で、両方に値があるところの集合が ±1 段で重ならない時刻の数を
    数え、0 の候補と 1 以下の候補を返す（書き込みの遅れで 1 点が狂うと、0 の候補は全部落ちる）"""
    global _pool
    ts_list = ts_list or REFINE_TS
    blocks = sorted(observed)
    cands = [(ar, dr, kr, sl, rr) for ar in REFINE_AR for dr, kr in rate_cands for sl in sls for rr in rrs]
    if not cands:
        return [], []
    afters = {b: eg_after(engine, probe, b) for b in blocks}
    patches = [dict(probe, **{"M.AR": ar, "M.DR": dr, "M.KR": kr, "M.SL": sl, "M.RR": rr, "M.EG": egt, "M.TL": 20}) for ar, dr, kr, sl, rr in cands]
    if _pool is None:
        from concurrent.futures import ProcessPoolExecutor
        _pool = ProcessPoolExecutor(WORKERS)
    curves = list(_pool.map(eg_candidate_curves, [engine] * len(patches), patches, [probe] * len(patches), [afters] * len(patches),
                            [blocks] * len(patches), [ts_list] * len(patches)))
    ok0, ok1 = [], []
    for c, cv in zip(cands, curves):
        bad = n = 0
        for b in blocks:
            for ts in ts_list:
                a = observed[b].get(ts, ([], None))[0]
                m = cv[b][ts][0]
                if a and m:
                    n += 1
                    if not {v + d for v in a for d in (-1, 0, 1)} & set(m):
                        bad += 1
        if n >= 3:
            if bad == 0:
                ok0.append(c)
            if bad <= 1:
                ok1.append(c)

    def show(ok):
        return (f"AR {sorted({c[0] for c in ok})} (DR, KSR) {sorted({c[1:3] for c in ok})} SL {sorted({c[3] for c in ok})}"
                + (f" RR {sorted({c[4] for c in ok})}" if len(rrs) > 1 else ""))
    log(f"    refine: {len(cands)} candidates drawn; {len(ok0)} agree at every time: {show(ok0)}")
    log(f"            {len(ok1)} agree but at most one time: {show(ok1)}")
    return ok0, ok1


def decided_sets(json_paths, patch):
    """rom の JSON（複数の録音）から、音色の (キャリア, モジュレータ) の組・FB・DM・DC の集合を、合った窓の TIE の内の集合の共通部分で
    出す。モジュレータが見えない窓は使わない。組が 1 つに決まらなければ組は None。
    1 つで組の決まるファイルがあれば、それだけを重ねる。決まらなかったファイルには外れた窓が混じっていて、重ねると共通部分が空になる（模型の VRC7 の
    6・15 は、b0fit.py では決まり、rom の窓とは重ならない）"""
    files = [Path(p).read_text(encoding="utf-8") for p in json_paths]
    alone = [f for f in files if (window_sets([f], patch) or [None])[0] is not None]
    return window_sets(alone or files, patch)


def window_sets(files, patch):
    """decided_sets の、JSON の文字列の並びを全部重ねる所"""
    sets = None
    for text in files:
        for e in json.loads(text):
            if e["patch"] != patch:
                continue
            for w in e["windows"]:
                if not w["fit"] or w.get("mod_unseen"):
                    continue
                s = near_sets(w["top"])
                if s is None:
                    continue
                s = [set(map(tuple, s[0]))] + [set(v) for v in s[1:5]]
                sets = s if sets is None else [a & b for a, b in zip(sets, s)]
    if sets is None:
        return None
    pairs, fbs, dms, dcs = sets[0], sorted(sets[1]), sorted(sets[2]), sorted(sets[3])
    # FB・DM・DC の共通部分が空なら、窓ごとの当てはめが食い違っている（YMF281 の 9 で、モジュレータが減衰して窓ごとに FB がずれた）。
    # 組も決まらないとして返し、呼ぶ側にその音色を飛ばさせる（集合の最初の値を取る所で落ちないように）
    if not (fbs and dms and dcs):
        return None, fbs, dms, dcs
    return (next(iter(pairs)) if len(pairs) == 1 else None), fbs, dms, dcs


def from_model(wav):
    """模型（--port MODEL:…）の描画か。record_if_needed が録音の隣に書く .port で見分ける"""
    port = Path(wav).with_suffix(".port")
    return port.exists() and port.read_text(encoding="utf-8").strip().upper().startswith("MODEL")


def shift_range(wav, width=0.1):
    """曲の時刻に対する録音の遅れを探す範囲（秒）。実チップの録音は 0.69 秒ほど遅れ、模型の描画は遅れない"""
    if from_model(wav):
        return np.arange(-0.01, 0.03, 0.0005)
    return np.arange(0.69 - width, 0.69 + width, 0.0005)


REUSE_ONLY = False
LATE_WARN = 10.0         # ms
RECORD_SLACK = 120.0     # 秒。台を開くまで・鳴らし始めるまでの待ち（--lead）・鳴らした後の録音（--tail）と、模型の描画の分


def record_if_needed(song, wav, port, device):
    """曲を実チップで鳴らして wav に録る。同じ曲を同じ --port（台とチップ）で録った録音があれば使い回す。録ったときの --port は
    wav の隣の .port に書く。曲が同じでもチップが違えば別の録音なので、.port が違えば録り直す。.port の無い録音（これを足す前の YM2413B の
    録音）は、--port がチップを名指ししない（COMn:CHIP の形でない）ときだけ使い回す"""
    vgm_path = wav.with_suffix(".vgm")
    port_path = wav.with_suffix(".port")
    names_chip = ":" in port and not port.upper().startswith("MSXGCA:")
    same_port = port_path.read_text(encoding="utf-8").strip() == port if port_path.exists() else not names_chip
    if wav.exists() and vgm_path.exists() and vgm_path.read_bytes() == song.to_bytes() and same_port:
        return
    if REUSE_ONLY:
        # 読み直しのつもりで値や --port を変えていると、黙って録り直して前の録音を上書きする（2 回）
        raise SystemExit(f"{wav} cannot be reused (the song or the port differs, or it is missing); not recording because of --reuse-only")
    import subprocess
    song.save(str(vgm_path))
    port_path.unlink(missing_ok=True)
    wav.with_suffix(".late.json").unlink(missing_ok=True)
    proc = subprocess.Popen([sys.executable, str(ROOT / "harness" / "vgm2hw.py"), str(vgm_path), "--port", port,
                             "--record", str(wav), "--device", str(device), "--late-log", str(wav.with_suffix(".late.json"))],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    # 台を開くか録るところで vgm2hw が戻らず、知らせが来ないまま 7 時間待った。曲の長さに RECORD_SLACK を足した時間で見切る。
    # 止まった vgm2hw はドライバの中で待っていて kill でも消えないことがあるので、kill の後は待たずに落ちる
    limit = song.time / R + RECORD_SLACK
    try:
        _, err = proc.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        proc.kill()
        vgm_path.unlink(missing_ok=True)
        raise SystemExit(f"vgm2hw did not finish within {limit:.0f} s (the board may be stuck)")
    if proc.returncode != 0:
        # vgm2hw は落ちても途中までの録音を書く。曲を残すと、次の実行がその録音を使い回す
        vgm_path.unlink(missing_ok=True)
        raise SystemExit(err[-500:])
    port_path.write_text(port + "\n", encoding="utf-8")
    # 遅れた書き込みの一覧は、音の外れが台の揺れか音色の違いかを後で分けるのに要る
    wav.with_suffix(".rec.txt").write_text(err, encoding="utf-8")
    worst = late_ms(err)
    if worst > LATE_WARN:
        print(f"WARNING: {wav.name}: a write was sent {worst:.0f} ms late; notes that do not match may be the board's timing, not the voice "
              f"({wav.with_suffix('.rec.txt').name})", flush=True)


def late_ms(report):
    """vgm2hw の報告の、最も遅れた書き込みの遅れ（ms）。報告は遅れの大きい順に並ぶ"""
    m = re.search(r"^  late: write \d+ at [\d.]+ s, ([\d.]+) ms", report, re.M)
    return float(m.group(1)) if m else 0.0


HW_ON_DB = 20        # 雑音の床（1ms ごとの大きさの下から 10%。鳴っている時間は録音の半分を超える）からこれだけ上を、鳴っている区間とする
HW_LATE = 0.7        # 頭がこれだけ遅れた音まで拾う（hw3 で 466ms 遅れた音があった。音の間隔は 1.0 秒以上あるので隣の音と取り違えない）
HW_SHIFTS = (-0.1, 3.0)   # 録音と曲の時刻のずれの幅（秒）。模型の描画は 0、実チップの録音は 0.7〜1.2 秒


def hw_notes(x, rate, n, hold=HW_HOLD, gap=HW_GAP):
    """hw_song・rom_song など、音を等間隔に並べた曲の n 音の (頭, 終わり)"""
    return hw_notes_at(x, rate, [HW_LEAD + i * (hold + gap) for i in range(n)])


def hw_notes_at(x, rate, nominal):
    """予定の頭の時刻 nominal の音の (頭, 終わり)（秒。見つからない音は None）。鍵盤を押す書き込みだけが 70〜310ms 遅れ、離す書き込みは
    予定どおりで、音が短くなることがある。録音と曲の時刻のずれは、遅れを許して割り当てられる音の数、予定どおり（±3ms）に鳴った音の数の
    順で最も多い候補を取る。前者だけでは、少し早めたずれも全部の音を割り当てられて同点になり、後者だけでは、1 音ずらしたずれと 1 音差しかない。
    ずれの候補は最初の 5 区間と最初の 5 音の組だけにする（音が数百あると、全部の組では重すぎる）。録り始めてから曲を鳴らすまでは 1 秒ほど
    なので、HW_SHIFTS の外の候補は捨てる。早く消える音が多い曲では、割り当てられる音の数が、何音もずらした候補で多くなることがある"""
    n = len(nominal)
    w = max(1, int(0.001 * rate))
    k = len(x) // w
    level = 20 * np.log10(np.sqrt(np.mean(x[:k * w].reshape(k, w) ** 2, axis=1)) + 1e-12)
    on = level > np.percentile(level, 10) + HW_ON_DB
    # 10ms より短い途切れはつなぐ
    gaps = np.flatnonzero(np.diff(on.astype(int)) != 0) + 1
    runs = np.split(np.arange(k), gaps)
    segs = []
    for r in runs:
        if on[r[0]]:
            if segs and r[0] - segs[-1][1] < 10:
                segs[-1][1] = r[-1] + 1
            else:
                segs.append([r[0], r[-1] + 1])
    segs = [(a * w / rate, b * w / rate) for a, b in segs if (b - a) * w / rate >= 0.1]

    def assign(shift):
        out = []
        for t in nominal:
            hit = [s for s in segs if -0.02 <= s[0] - (t + shift) <= HW_LATE]
            out.append(hit[0] if hit else None)
        return out

    def score(shift):
        got = assign(shift)
        return (sum(g is not None for g in got), sum(g is not None and abs(g[0] - t - shift) <= 0.003 for g, t in zip(got, nominal)))

    shifts = [s - t for s, _ in segs[:5] for t in nominal[:5]]
    shifts = [v for v in shifts if HW_SHIFTS[0] <= v <= HW_SHIFTS[1]] or shifts
    if not shifts:
        return [None] * n
    return assign(max(shifts, key=score))


def truth_patch(seed, k, tl_min=0):
    """道具の確かめに使う乱数のユーザー音色。エンベロープは平ら（描く候補と同じ形）、AM・VIB は切る。TL は tl_min〜63"""
    rng = random.Random(f"modfit-{seed}-{k}")
    return dict(HOLD_BASE, **{"C.ML": rng.choice(MULTS), "M.ML": rng.choice(MULTS), "M.FB": rng.randrange(8),
                              "M.DM": rng.randrange(2), "C.DC": rng.randrange(2), "M.TL": rng.randrange(tl_min, 64)})


def main(argv=None):
    ap = argparse.ArgumentParser(description="持続の音の線を模型の描画と突き合わせ、MULT・FB・DM・DC と実効の TL を選ぶ")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ft = sub.add_parser("fit")
    ft.add_argument("--rec", required=True)
    ft.add_argument("--patches", required=True)
    ft.add_argument("--engine", required=True)
    ft.add_argument("--json")
    tr = sub.add_parser("truth")
    tr.add_argument("--seed", required=True)
    tr.add_argument("--truths", required=True)
    tr.add_argument("--engine", required=True)
    tr.add_argument("--json")
    hw = sub.add_parser("hwtruth", help="乱数の正解を実チップで録り、模型の描画と突き合わせる")
    hw.add_argument("--seed", required=True)
    hw.add_argument("--truths", required=True)
    hw.add_argument("--engine", required=True)
    hw.add_argument("--port", required=True)
    hw.add_argument("--device", required=True)
    hw.add_argument("--out", required=True, help="録音の WAV（あれば使い回す）")
    hw.add_argument("--only", help="当てる正解の番号（曲は --truths の全部で作る）")
    hw.add_argument("--hold", type=float, default=HW_HOLD, help="1 音を鳴らす秒数。書き込みの遅れで音が縮んでも窓が入るよう、新しく録るときは長くする")
    hw.add_argument("--tl-min", type=int, default=0, help="正解のモジュレータの TL の下限（天井に近い TL の確かめに使う）")
    hw.add_argument("--json")
    rf = sub.add_parser("reflag", help="rom・hwtruth の JSON の窓の「モジュレータが見えない」の印を、黙ったモジュレータとの比べで付け直す")
    rf.add_argument("--in", dest="inp", required=True)
    rf.add_argument("--wav", required=True, help="その JSON を作った録音")
    rf.add_argument("--engine", required=True)
    rf.add_argument("--json", required=True)
    rm = sub.add_parser("rom", help="内蔵音色を TEST の b1 を立てて実チップで録り、模型の描画と突き合わせる")
    rm.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    rm.add_argument("--engine", required=True)
    rm.add_argument("--port", required=True)
    rm.add_argument("--device", required=True)
    rm.add_argument("--out", required=True, help="録音の WAV（あれば使い回す）")
    rm.add_argument("--only", help="当てる音色の番号（曲は --patches の全部で作る）")
    rm.add_argument("--hold", type=float, default=ROM_HOLD)
    rm.add_argument("--windows", type=lambda s: [float(v) for v in s.split(",")],
                    help="窓の始まり（音の頭から秒。省くと ROM_WINDOWS）。速く減衰する音色は 0.5 秒より前に小さくなるので早い窓を使う")
    rm.add_argument("--switch-in", type=float, metavar="PRIME",
                    help="キーオンを通さず、SWITCH_PRIMER を PRIME 秒鳴らしてから内蔵音色に替える（キーオンで黙るモジュレータ）")
    rm.add_argument("--primer-ar", type=lambda s: tuple(int(v) for v in s.split(",")), metavar="C,M",
                    help="下ごしらえの (C.AR, M.AR)。替えた後にアタックが進まない音色で、キャリアを大きく、モジュレータを深く止める")
    rm.add_argument("--primer-msl", type=int, metavar="SL",
                    help="下ごしらえのモジュレータを持続の段の SL に置く（アタックが進む音色で、内蔵音色の EGT 1 なら深い所で止まる）")
    rm.add_argument("--primer-csl", type=int, metavar="SL", help="下ごしらえのキャリアを持続の段の SL に置く（出口の歪みを床の下に）")
    rm.add_argument("--json")
    kt = sub.add_parser("ksltruth", help="KSL の当てはめを乱数の正解で確かめる（--out があれば実チップで録る。無ければ模型で描く）")
    kt.add_argument("--seed", required=True)
    kt.add_argument("--truths", required=True)
    kt.add_argument("--engine", required=True)
    kt.add_argument("--port")
    kt.add_argument("--device")
    kt.add_argument("--out")
    kt.add_argument("--json")
    rk = sub.add_parser("romksl", help="内蔵音色をブロック 2・4・6 で録り、モジュレータの KSL を当てる")
    rk.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    rk.add_argument("--rom-json", required=True, help="rom の JSON（カンマで区切って複数）。組・FB・DM・DC の集合をここから取る")
    rk.add_argument("--engine", required=True)
    rk.add_argument("--port", required=True)
    rk.add_argument("--device", required=True)
    rk.add_argument("--out", required=True)
    rk.add_argument("--only")
    rk.add_argument("--json")
    rk.add_argument("--windows", type=lambda s: [float(v) for v in s.split(",")], help="窓の始まり（音の頭から秒。省くと ROM_WINDOWS）")
    rk.add_argument("--switch-in", type=float, metavar="PRIME", help="rom の --switch-in と同じ（ブロックごとに下ごしらえの音から替える）")
    rk.add_argument("--primer-ar", type=lambda s: tuple(int(v) for v in s.split(",")), metavar="C,M")
    rk.add_argument("--primer-msl", type=int, metavar="SL")
    rk.add_argument("--primer-csl", type=int, metavar="SL", help="下ごしらえのキャリアを持続の段の SL に置く")
    rk.add_argument("--primer-same-block", action="store_true", help="下ごしらえをいつもブロック 4 で鳴らす（アタックの途中で止める形で KSL を読む）")
    tt = sub.add_parser("tltruth", help="TL の当てはめ（切り替え）を乱数の正解で確かめる（--out があれば実チップ、無ければ模型）")
    tt.add_argument("--seed", required=True)
    tt.add_argument("--truths", required=True)
    tt.add_argument("--engine", required=True)
    tt.add_argument("--port")
    tt.add_argument("--device")
    tt.add_argument("--out")
    tt.add_argument("--json")
    rt = sub.add_parser("romtl", help="内蔵音色から探り音色に切り替えて、モジュレータの TL を当てる")
    rt.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    rt.add_argument("--rom-json", required=True)
    rt.add_argument("--ksl-json", required=True, help="romksl の JSON")
    rt.add_argument("--engine", required=True)
    rt.add_argument("--port", required=True)
    rt.add_argument("--device", required=True)
    rt.add_argument("--out", required=True)
    rt.add_argument("--json")
    et = sub.add_parser("egtruth", help="モジュレータのエンベロープの当てはめを乱数の正解で確かめる（--out があれば実チップ、無ければ模型）")
    et.add_argument("--seed", required=True)
    et.add_argument("--truths", required=True)
    et.add_argument("--engine", required=True)
    et.add_argument("--port")
    et.add_argument("--device")
    et.add_argument("--out")
    et.add_argument("--json")
    et.add_argument("--fast", action="store_true", help="早い時刻を密にした並び（EG_TS_FAST）で測る")
    et.add_argument("--fast-truths", action="store_true", help="速い減衰に寄せた正解（eg_truth_fast）を使う")
    re_ = sub.add_parser("romeg", help="内蔵音色から探り音色に早い時刻で切り替えて、モジュレータのエンベロープ（SL・DR・KSR）を当てる")
    re_.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    re_.add_argument("--rom-json", required=True)
    re_.add_argument("--engine", required=True)
    re_.add_argument("--port", required=True)
    re_.add_argument("--device", required=True)
    re_.add_argument("--out", required=True)
    re_.add_argument("--json")
    re_.add_argument("--fast", action="store_true", help="早い時刻を密にした並び（EG_TS_FAST）で測る")
    rf_ = sub.add_parser("egrefine", help="egtruth・romeg の JSON の L(t) に、候補を模型で描いて比べてエンベロープを詰める")
    rf_.add_argument("--json-in", required=True)
    rf_.add_argument("--keys", required=True)
    rf_.add_argument("--engine", required=True)
    rf_.add_argument("--seed", help="egtruth の JSON のとき、その seed")
    rf_.add_argument("--rom-json", help="romeg の JSON のとき、組・FB・DM・DC の出どころ")
    rf_.add_argument("--json")
    rf_.add_argument("--sl-json", help="SL を取る JSON（通常の時刻の並びの egtruth・romeg）。無ければ --json-in の SL")
    rf_.add_argument("--fast-truths", action="store_true", help="--seed の正解が eg_truth_fast のもの")
    args = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    if args.cmd == "reflag":
        rate, x = hwcheck.read_wav(args.wav)
        x = x - np.median(x)
        entries = json.loads(Path(args.inp).read_text(encoding="utf-8"))
        flips = 0
        for e in entries:
            name = e.get("patch", e.get("truth"))
            for a, w in zip(e.get("starts", []), e.get("windows", [])):
                if w.get("best") is None:
                    continue
                v = line_vector(x, rate, e["note"][0] + a)
                c, _, _, _, dc, _ = w["best"]
                es = silent_error(args.engine, v, c, dc)
                # 録音から取り直した線が、保存した当てはめと同じものかを、最良の候補を描き直した誤差で見る
                eb = distance(v, song_vectors(args.engine, [tuple(w["best"])])[0])
                unseen = es <= w["error"] + TIE
                flips += unseen != w.get("mod_unseen")
                log(f"{name} window {a}: best {w['best']} error {w['error']:.4f} (redrawn {eb:.4f}), silent {es:.4f}, "
                    f"unseen {w.get('mod_unseen')} -> {unseen}")
                w["error_silent"] = es
                w["mod_unseen"] = unseen
        log(f"{flips} windows changed")
        Path(args.json).write_text(json.dumps(entries, indent=1, default=str), encoding="utf-8")
        return 0
    if args.cmd == "egrefine":
        entries = {e["key"]: e for e in json.loads(Path(args.json_in).read_text(encoding="utf-8"))}
        out = []
        for k in [int(v) for v in args.keys.split(",")]:
            e = entries[k]
            if args.seed:
                v = (eg_truth_fast if args.fast_truths else eg_truth)(args.seed, k)
                probe = eg_probe((v["C.ML"], v["M.ML"]), v["M.FB"], v["M.DM"], v["C.DC"])
                truth = (v["M.AR"], v["M.DR"], v["M.KR"], v["M.SL"])
            else:
                pair, fbs, dms, dcs = decided_sets(args.rom_json.split(","), k)
                probe = eg_probe(pair, fbs[0], dms[0], dcs[0])
                truth = None
            observed = {int(b): {float(t): o for t, o in c.items()} for b, c in e["curves"].items()}
            sl = e["sl"]
            if args.sl_json:
                sl = next(x["sl"] for x in json.loads(Path(args.sl_json).read_text(encoding="utf-8")) if x["key"] == k)
            sls = sl if isinstance(sl, list) else (list(range(int(sl.split()[-1]), 16)) if sl else list(range(16)))
            log(f"{'truth' if truth else 'patch'} {k}: SL {sls}" + (f"; truth (AR, DR, KSR, SL) {truth}" if truth else ""))
            ts_obs = sorted({t for c in observed.values() for t in c if t <= 0.3})
            ok, ok1 = eg_refine(args.engine, probe, observed, sls, [(dr, kr) for dr in range(1, 16) for kr in (0, 1)], log, ts_list=ts_obs)
            if truth:
                for name, oo in (("every time", ok), ("all but one", ok1)):
                    hit = any(c[1] == truth[1] and c[2] == truth[2] and c[3] == truth[3] for c in oo)
                    log(f"    {name}: truth (DR, KSR, SL) {'inside' if hit else 'OUTSIDE'}; AR {'inside' if any(c[0] == truth[0] for c in oo) else 'OUTSIDE'}")
            out.append({"key": k, "truth": truth, "candidates": ok, "candidates_one_off": ok1})
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        return 0

    if args.cmd in ("egtruth", "romeg"):
        if args.cmd == "egtruth":
            ks = [int(v) for v in args.truths.split(",")]
            voices = [(eg_truth_fast if args.fast_truths else eg_truth)(args.seed, k) for k in ks]
            probes = [eg_probe((v["C.ML"], v["M.ML"]), v["M.FB"], v["M.DM"], v["C.DC"]) for v in voices]
        else:
            ks, voices, probes = [], [], []
            for k in [int(v) for v in args.patches.split(",")]:
                d = decided_sets(args.rom_json.split(","), k)
                if d is None or d[0] is None:
                    log(f"patch {k}: the MULT pair is not decided; skipped")
                    continue
                pair, fbs, dms, dcs = d
                ks.append(k)
                voices.append(k)
                probes.append(eg_probe(pair, fbs[0], dms[0], dcs[0]))
        ts_list = EG_TS_FAST if args.fast else EG_TS
        song, nominal = eg_song(voices, probes, ts_list=ts_list)
        if args.out:
            wav = Path(args.out)
            record_if_needed(song, wav, args.port, args.device)
            rate, x = hwcheck.read_wav(str(wav))
        else:
            rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), args.engine, "OPLL", rate=RATE)
            x = np.array(left, dtype=float)
        x = x - np.median(x)
        notes = hw_notes_at(x, rate, nominal)
        table = rate_table(args.engine, ROOT / "out" / "hw" / "modfit" / "eg_rate_table.json")
        out = []
        n_ts = len(ts_list)
        for i, (k, v, probe) in enumerate(zip(ks, voices, probes)):
            if isinstance(v, dict):
                truth = (v["M.AR"], v["M.DR"], v["M.SL"], v["M.KR"])
                log(f"truth {k}: MULT {(v['C.ML'], v['M.ML'])} FB {v['M.FB']} DM {v['M.DM']} DC {v['C.DC']} TL {v['M.TL']}; (AR, DR, SL, KSR) = {truth}")
            else:
                truth = None
                log(f"patch {k}: probe MULT {(probe['C.ML'], probe['M.ML'])} FB {probe['M.FB']} DM {probe['M.DM']} DC {probe['C.DC']}")
            shapes, curves = {}, {}
            for j, b in enumerate(EG_BLOCKS):
                i0 = (i * len(EG_BLOCKS) + j) * n_ts
                curves[b] = eg_measure(x, rate, notes[i0:i0 + n_ts], eg_after(args.engine, probe, b), b, ts_list)
                shapes[b] = decay_shape(curves[b])
                log(f"    block {b}: L(t) " + " ".join(f"{ts}:{curves[b][ts][0]}" for ts in ts_list)
                    + f" -> plateau {shapes[b][0]}, slope {None if shapes[b][1] is None else round(shapes[b][1], 1)} TL/s, start "
                    + f"{None if shapes[b][2] is None else round(shapes[b][2], 4)} s")
            sl, cands = eg_decide(shapes, table, log)
            if truth is not None:
                hit_sl = truth[2] in sl if isinstance(sl, list) else (sl is not None and truth[2] >= int(sl.split()[-1]))
                hit_rate = (truth[1], truth[3]) in cands
                log(f"    truth SL {'inside' if hit_sl else 'OUTSIDE'}; truth (DR, KSR) {'inside' if hit_rate else 'OUTSIDE'}")
            out.append({"key": k, "truth": truth, "curves": {str(b): {str(t): o for t, o in c.items()} for b, c in curves.items()},
                        "shapes": {str(b): s for b, s in shapes.items()}, "sl": sl, "cands": cands})
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        return 0

    if args.cmd in ("tltruth", "romtl"):
        items = []      # (番号, 鳴らす音, 探り音色, 組, FB の集合, DM の集合, DC, KSL, 正解の TL)
        if args.cmd == "tltruth":
            for k in [int(v) for v in args.truths.split(",")]:
                v = tl_truth(args.seed, k)
                pair = (v["C.ML"], v["M.ML"])
                items.append((k, v, probe_patch(pair, v["M.FB"], v["M.DM"], v["C.DC"]), pair, [v["M.FB"]], [v["M.DM"]], v["C.DC"],
                              v["M.KSL"], v["M.TL"]))
        else:
            ksl = {e["key"]: e for e in json.loads(Path(args.ksl_json).read_text(encoding="utf-8")) if "key" in e}
            for k in [int(v) for v in args.patches.split(",")]:
                d = decided_sets(args.rom_json.split(","), k)
                e = ksl.get(k)
                if d is None or d[0] is None or e is None or not e.get("result"):
                    log(f"patch {k}: the MULT pair or the KSL is not available; skipped")
                    continue
                ks_sets = [set(v) for v in e["result"].values()]
                kset = sorted(set.intersection(*ks_sets)) if ks_sets else []
                if len(kset) != 1:
                    log(f"patch {k}: KSL not decided {kset}; skipped")
                    continue
                pair, fbs, dms, dcs = d
                items.append((k, k, probe_patch(pair, fbs[0], dms[0], dcs[0]), pair, fbs, dms, dcs[0], kset[0], None))
        song = switch_song([it[1] for it in items], [it[2] for it in items])
        if args.out:
            wav = Path(args.out)
            record_if_needed(song, wav, args.port, args.device)
            rate, x = hwcheck.read_wav(str(wav))
        else:
            rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), args.engine, "OPLL", rate=RATE)
            x = np.array(left, dtype=float)
        x = x - np.median(x)
        per = 1 + len(TL_TS) * len(TL_OFFSETS)
        notes = hw_notes(x, rate, len(items) * per, TL_HOLD, TL_GAP)
        out = []
        for i, (k, v, probe, pair, fbs, dms, dc, mksl, truth_tl) in enumerate(items):
            log(f"{'truth' if truth_tl is not None else 'patch'} {k}: MULT {pair} FB {fbs} DM {dms} DC {dc} KSL {mksl}"
                + (f"; truth TL {truth_tl}, DR {v['M.DR']}, SL {v['M.SL']}, KSR {v['M.KR']}" if truth_tl is not None else ""))
            tl, rows = tl_fit(x, rate, notes[i * per:(i + 1) * per], args.engine, pair, fbs, dms, dc, mksl, probe, log)
            out.append({"key": k, "tl": tl, "truth_tl": truth_tl, "rows": rows})
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        return 0

    def block_vectors(x, rate, notes, i0, starts):
        """i0 番目から KSL_BLOCKS の数だけ続く音の、{ブロック: {窓の時刻: 線の大きさ}}"""
        out_v = {}
        for j, b in enumerate(KSL_BLOCKS):
            note = notes[i0 + j]
            if note is None:
                return None
            t0, t1 = note
            out_v[b] = {a: line_vector(x, rate, t0 + a, unit_of(b)) for a in starts if t0 + a + SPAN <= t1 - 0.01}
        return out_v

    out = []
    if args.cmd in ("ksltruth", "romksl"):
        if args.cmd == "ksltruth":
            ks = [int(v) for v in args.truths.split(",")]
            voices = [ksl_truth(args.seed, k) for k in ks]
            hold, gap, starts = KSL_HOLD, HW_GAP, HW_WINDOWS
        else:
            ks = [int(v) for v in args.patches.split(",")]
            voices = ks
            hold, gap, starts = ROM_HOLD, ROM_GAP, (args.windows or ROM_WINDOWS)
        nominal = None
        if getattr(args, "switch_in", None) is not None:
            song, nominal = rom_switch_song(voices, args.switch_in, hold, args.primer_ar, args.primer_msl, blocks=KSL_BLOCKS, gap=gap,
                                            primer_csl=args.primer_csl, primer_same_block=args.primer_same_block)
        else:
            song = voice_song(voices, hold, gap)
        if args.out:
            wav = Path(args.out)
            record_if_needed(song, wav, args.port, args.device)
            rate, x = hwcheck.read_wav(str(wav))
        else:
            rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), args.engine, "OPLL", rate=RATE)
            x = np.array(left, dtype=float)
        x = x - np.median(x)
        notes = hw_notes_at(x, rate, nominal) if nominal else hw_notes(x, rate, len(voices) * len(KSL_BLOCKS), hold, gap)
        only = set(int(v) for v in args.only.split(",")) if getattr(args, "only", None) else set(ks)
        for i, (k, v) in enumerate(zip(ks, voices)):
            if k not in only:
                continue
            if args.cmd == "ksltruth":
                pair, fbs, dms, dcs = (v["C.ML"], v["M.ML"]), [v["M.FB"]], [v["M.DM"]], [v["C.DC"]]
                log(f"truth {k}: MULT {pair} FB {v['M.FB']} DM {v['M.DM']} DC {v['C.DC']} TL {v['M.TL']} KSL {v['M.KSL']}")
            else:
                d = decided_sets(args.rom_json.split(","), k)
                log(f"patch {k}: decided {d}")
                if d is None or d[0] is None:
                    log("    the MULT pair is not decided; skipped")
                    out.append({"patch": k, "skipped": True})
                    continue
                pair, fbs, dms, dcs = d
            vb = block_vectors(x, rate, notes, i * len(KSL_BLOCKS), starts)
            if vb is None:
                log("    a note not found")
                out.append({"key": k, "result": None})
                continue
            res, table = ksl_fit(vb, args.engine, pair, fbs, dms, dcs, log)
            ex = ksl_extrapolate(table, log) if getattr(args, "switch_in", None) is not None else None
            out.append({"key": k, "truth_ksl": v["M.KSL"] if isinstance(v, dict) else None, "result": {str(a): r for a, r in res.items()},
                        "table": table, "extrapolated": ex})
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        return 0
    if args.cmd == "rom":
        ks = [int(v) for v in args.patches.split(",")]
        wav = Path(args.out)
        if args.switch_in is not None:
            song, nominal = rom_switch_song(ks, args.switch_in, args.hold, args.primer_ar, args.primer_msl, primer_csl=args.primer_csl)
        else:
            song, nominal = rom_song(ks, args.hold), None
        record_if_needed(song, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
        x = x - np.median(x)
        only = set(int(v) for v in args.only.split(",")) if args.only else set(ks)
        w1 = max(1, int(0.001 * rate))
        lv = 10 * np.log10(np.mean(x[:len(x) // w1 * w1].reshape(-1, w1) ** 2, axis=1) + 1e-24)
        floor_db = float(np.percentile(lv, 10))
        notes = hw_notes_at(x, rate, nominal) if nominal else hw_notes(x, rate, len(ks), args.hold, ROM_GAP)
        for k, note in zip(ks, notes):
            if k not in only:
                continue
            log(f"patch {k}")
            if note is None:
                log("    note not found")
                out.append({"patch": k, "windows": []})
                continue
            t0, t1 = note
            starts = [a for a in (args.windows or ROM_WINDOWS) if t0 + a + SPAN <= t1 - 0.01]
            # 窓の大きさ（広い帯域の雑音の床から）。描く候補は 0dB の大きさなので、減衰して小さくなった窓では DAC の刻みの歪みが合わず、
            # 「合う組が無い」と出ることがある
            levels = [round(10 * np.log10(np.mean(x[int((t0 + a) * rate):int((t0 + a + SPAN) * rate)] ** 2) + 1e-24) - floor_db, 1)
                      for a in starts]
            log(f"    note {t0:.3f}-{t1:.3f} s; windows from {starts}; window levels above the noise floor {levels} dB")
            vecs = [line_vector(x, rate, t0 + a) for a in starts]
            out.append({"patch": k, "note": note, "starts": starts, "levels": levels, "windows": fit_vectors(vecs, args.engine, log) if vecs else []})
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        return 0
    if args.cmd == "hwtruth":
        ks = [int(v) for v in args.truths.split(",")]
        truths = [truth_patch(args.seed, k, args.tl_min) for k in ks]
        wav = Path(args.out)
        record_if_needed(hw_song(truths, args.hold), wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
        x = x - np.median(x)
        only = set(int(v) for v in args.only.split(",")) if args.only else set(ks)
        for k, truth, note in zip(ks, truths, hw_notes(x, rate, len(truths), args.hold)):
            if k not in only:
                continue
            tv = (truth["C.ML"], truth["M.ML"], truth["M.FB"], truth["M.DM"], truth["C.DC"], truth["M.TL"])
            log(f"truth {k}: {tv}")
            if note is None:
                log("    note not found")
                out.append({"truth": tv, "windows": []})
                continue
            t0, t1 = note
            starts = [a for a in HW_WINDOWS if t0 + a + SPAN <= t1 - 0.01]
            log(f"    note {t0:.3f}-{t1:.3f} s; windows from {starts}")
            if not starts:
                out.append({"truth": tv, "note": note, "windows": []})
                continue
            vecs = [line_vector(x, rate, t0 + a) for a in starts]
            out.append({"truth": tv, "note": note, "starts": starts, "windows": fit_vectors(vecs, args.engine, log)})
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        return 0
    if args.cmd == "fit":
        rate, x = hwcheck.read_wav(args.rec)
        x = x - np.median(x)
        for p in [int(v) for v in args.patches.split(",")]:
            t0 = note_start(x, rate, p)
            log(f"patch {p}")
            vecs = [line_vector(x, rate, t0 + a) for a in WINDOWS]
            out.append({"patch": p, "windows": fit_vectors(vecs, args.engine, log)})
    else:
        for k in [int(v) for v in args.truths.split(",")]:
            truth = truth_patch(args.seed, k)
            tv = (truth["C.ML"], truth["M.ML"], truth["M.FB"], truth["M.DM"], truth["C.DC"], truth["M.TL"])
            log(f"truth {k}: {tv}")
            # 正解を描く（render_grid は DM・DC を振るので、正解の値の音を取る）
            one = {cb: v for cb, v in render_grid(args.engine, [(truth["C.ML"], truth["M.ML"])], fbs=[truth["M.FB"]],
                                                   tls=[truth["M.TL"]]).items() if cb[3] == truth["M.DM"] and cb[4] == truth["C.DC"]}
            vec = next(iter(one.values()))
            res = fit_vectors([vec], args.engine, log)
            out.append({"truth": tv, "windows": res})
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
