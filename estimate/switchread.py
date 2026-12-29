"""切り替えの形（modfit の rom_switch_song。下ごしらえでキャリアとモジュレータを持続の段に置いてから内蔵音色に替える）で鳴らした
内蔵音色から、キャリアの持続の段と離した後の速さ、C.KSL、AM・VIB を読む。

    py estimate/switchread.py rr --wav REC.wav --patches K,... --primer-msl M --primer-csl C [--json OUT]
    py estimate/switchread.py cksl --wav REC.wav --patches K,... --primer-msl M --primer-csl C --engine DLL [--json OUT]
    py estimate/switchread.py lfo --rom-json A.json,B.json --mod K:KSL:TL,... [--cksl K:KSL,...] --engine DLL --port P --device N
                                  --out REC.wav --patches K,...[,Kh] [--json OUT]
    py estimate/switchread.py ar --rom-json A.json,B.json --engine DLL --port P --device N --out REC.wav --patches K,... [--blocks 4,6]
                                 [--truths CML:CAR:CKR,...] [--ruler PREFIX [--ruler-ars 5-12]] [--json OUT]
    py estimate/switchread.py rel --wav REC.wav --patches K,... --primer-msl 15 --primer-csl C --rom-json A.json,B.json --engine DLL [--json OUT]
    py estimate/switchread.py lfodecay --rom-json A.json,B.json --engine DLL --port P --device N --out REC.wav --patches K,...
                                       [--truth K:BBBB,...] [--primer-msl 0] [--primer-csl 3] [--primer-mar AR] [--prime 0.1]
                                       [--peak-below 25] [--json OUT]
    py estimate/switchread.py mdecay --rom-json A.json,B.json [--mod K:KSL:TL,...] --engine DLL --port P --device N --out REC.wav --patches K,...
                                     [--blocks 2,4,6] [--json OUT]

rr と cksl は `modfit.py romksl --switch-in 0.1 --primer-msl M --primer-csl C` の録音を読む（録り直さない。録音の隣の .vgm が、引数から
作った曲と同じでなければ止まる）。替えた後は内蔵音色の EG だけが効くので、キャリアは下ごしらえの SL の深さから、内蔵音色の C.EGT・C.RR で
動く。押している間に下がらなければ EGT 1 か RR 0、離した後の速さは EGT 1 なら RR、EGT 0 なら 7。
- rr: 2ms ごとの大きさの、押している間（替えて HOLD_FROM 秒から離すまで）と離した後（床の FLOOR_ABOVE dB 上に着くまで）の傾きを、
  速さの表（modfit.rate_table）と log2 の比 RATE_TOL の内で比べる。ブロック 2 は、下ごしらえのモジュレータの深さで押している間の大きさが
  変わり（台の低い音域の特性と音色の形が重なる見込み）、傾きも表から外れたので、ブロック 4・6 の候補の共通部分で決める
- cksl: モジュレータを深く止めた録音（--primer-msl 15）で、押している間の大きさのブロック 4→6 の差を、キャリアだけの音を C.KSL 0〜3 で
  模型が描いた差と比べる。押している間に下がる音色（CKSL_FLAT より急な傾き）は、下がる速さがブロックで違うので、床の上の包絡に直線を当てて、
  替えた時刻まで戻した大きさで比べる
- lfo: 下ごしらえの間は TEST の b1 で LFO を止め、替える書き込みと同時に戻して、平らな音にした揺れを lfofit の 16 通りと比べる。比べる
  ユーザー音色は、組・FB・DM・DC（--rom-json）と M.KSL・M.TL（--mod）を持ち、キャリアを SL 3、モジュレータを TL・KSL だけの大きさに置く。
  番号に h を付けた音は LFO を止めたまま鳴らし、模型の (0, 0, 0, 0) と比べる（LFO と関係の無い揺れが、模型と台で合うかを見る）
- ar: 下ごしらえでキャリアをアタックの途中（AR 3）、モジュレータを持続の段の −45dB に置き、替えた後のキャリアの残りのアタックが頂上から
  AR_FROM〜AR_TO dB を通る時間を、模型がキーオンから描いた C.AR・C.KSR ごとの時間の幅（キーオンの位置を変えた最小〜最大）と比べる。
  1 音を AR_REPEAT 回鳴らし、AR_MAJORITY 回以上が幅に入る値を、ブロック 4・6 の共通部分で決める。模型の時間が AR とともに縮まらなく
  なる所から上（ar_limits。C.MULT 1 では KSR 0 が AR 12、KSR 1 が AR 10 から）は決めない。その 1 つ手前の、読める端の AR も、
  もっと速い音と見分けられないので決めない。C.DC 1 の音色は、包絡を解析信号でなく
  キャリアの 1 周期の窓の実効値で取り、物差しも同じ取り方で描く。--ruler は、物差しを模型でなく同じ台・同じチップのユーザー音色で録る
  （C.MULT ½ は低い音域で台の特性がアタックを鈍らせ、模型の物差しより長く出る）
- lfodecay: lfofit の、LFO を動かした音と止めた音を対にして窓ごとに比べる読み方を、切り替えの形の曲で回す。押している間に
  キャリアやモジュレータが下がる音色の AM・VIB のため。帰還の強い音色は線が揺れて残らず（YMF281 の 15・9）、モジュレータの浅い音色は
  キャリアの VIB が隠れる（同じ 11）ので、--primer-msl でモジュレータを深く置く
- mdecay: 下ごしらえでモジュレータを減衰の段の 0dB（DR 0・SL 15）、キャリアを持続の段に置いて替える。モジュレータは内蔵音色の M.DR・
  KSR で M.SL まで下がるので、時刻ごとの実効の TL から M.SL と (DR, KSR) を読む。キャリアが先に消えてモジュレータの減衰が見えない音色
  （YM2423 の 11）と、キーオンでモジュレータが黙る音色（YMF281 の 14）のため
- rel: モジュレータを深く止めた録音（--primer-msl 15）で、離した後の包絡が −3dB から −24dB に下がる時間を、模型が持続の段の SL 3 から
  離した RR ごとの時間の幅と比べ、ブロック 4・6 の共通部分で決める。2ms ごとの実効値の rr では点の足りない速い RR のためのもので、
  遅い RR（KSR 0 で RR 5 以下など）は離してから次の音までに −24dB に届かず、模型の幅が崩れるので読まない（REL_TIGHT）
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "harness"))
import hwcheck  # noqa: E402
import lfofit as lf  # noqa: E402
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

PRIME = 0.1
FRAME = 0.002
HOLD_FROM = 0.2
LEVEL_FROM, LEVEL_TO = 0.3, 2.8
FLOOR_FROM, FLOOR_TO = 0.05, 0.4     # 最初の下ごしらえ（HW_LEAD − 0.1 秒）より前
FLOOR_ABOVE = 10.0
RELEASE_SPAN = 0.85                  # 離してから次の下ごしらえの書き込みまで（ROM_GAP − 0.1 秒）より短く
MIN_POINTS = 5
KSL_TOL = 1.0                        # dB。C.KSL の 1 段の差（ブロック 4→6 で 3dB 以上）の 3 分の 1
CKSL_FLAT = 0.5                      # dB/秒。YM2423 の平らな音色は 0.17 以下、持続の段で RR 2 の音色は 5.8〜8.3
FALL_FROM = 0.01                     # 替えた書き込みと音の頭の検出のずれを避ける
FALL_SMOOTH = 10                     # 床に着いた所を決めるときに均す点の数（20ms）
FALL_POINTS = 25                     # 50ms
FALL_DEPTH = 24.0
DECIDE_BLOCKS = (4, 6)
MDECAY_STARTS = [0.02, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.4]
LFO_CSL = 3
TABLE = ROOT / "out" / "hw" / "modfit" / "eg_rate_table.json"


def switch_notes(wav, patches, msl, csl):
    """romksl --switch-in の録音の、音ごとの (番号, ブロック, 替えた時刻)。.vgm が引数から作った曲と違えば止まる"""
    song, nominal = mf.rom_switch_song(patches, PRIME, mf.ROM_HOLD, None, msl, blocks=mf.KSL_BLOCKS, gap=mf.ROM_GAP, primer_csl=csl)
    vgm_path = Path(wav).with_suffix(".vgm")
    if not vgm_path.exists() or vgm_path.read_bytes() != song.to_bytes():
        raise SystemExit(f"{vgm_path}: not the song of these --patches / --primer-msl / --primer-csl")
    rate, x = hwcheck.read_wav(str(wav))
    x = np.asarray(x, dtype=float)
    x = x - np.median(x)
    heads = mf.hw_notes_at(x, rate, nominal)
    keys = [(k, b) for k in patches for b in mf.KSL_BLOCKS]
    return rate, x, [(k, b, None if h is None else h[0]) for (k, b), h in zip(keys, heads)]


def envelope(x, rate, a, b):
    w = int(FRAME * rate)
    seg = x[int(a * rate):int(b * rate)]
    n = len(seg) // w
    lv = 20 * np.log10(np.sqrt(np.mean(seg[:n * w].reshape(n, w) ** 2, axis=1)) + 1e-12)
    return a + (np.arange(n) + 0.5) * FRAME, lv


def slope(t, lv):
    return float(np.polyfit(t, lv, 1)[0]) if len(t) >= MIN_POINTS else None


def rate_candidates(s, block, table):
    if s is None or s >= 0:
        return []
    return [(r, k) for k in (0, 1) for r in range(1, 16)
            if table.get((r, k, block)) not in (None, 0) and abs(np.log2(s / table[(r, k, block)])) <= mf.RATE_TOL]


def read_rr(args, log):
    patches = [int(v) for v in args.patches.split(",")]
    rate, x, notes = switch_notes(args.wav, patches, args.primer_msl, args.primer_csl)
    table = {tuple(k): v for k, v in json.loads(TABLE.read_text(encoding="utf-8"))}
    _, fl = envelope(x, rate, FLOOR_FROM, FLOOR_TO)
    floor = float(np.median(fl))
    log(f"floor {floor:.1f} dB ({FRAME * 1000:.0f} ms rms)")
    per = {}
    for k, b, head in notes:
        if head is None:
            log(f"patch {k} block {b}: note not found")
            continue
        t, lv = envelope(x, rate, head, head + mf.ROM_HOLD)
        m = (t > head + HOLD_FROM) & (lv > floor + FLOOR_ABOVE)
        s_hold = slope(t[m], lv[m])
        ko = head + mf.ROM_HOLD
        t2, lv2 = envelope(x, rate, ko - 0.02, ko + RELEASE_SPAN)
        before = float(np.median(lv2[t2 < ko - 0.004]))
        below = np.flatnonzero((t2 > ko) & (lv2 < floor + FLOOR_ABOVE))
        cut = t2[below[0]] if len(below) else np.inf
        # 床に着いた後の雑音の点を混ぜると傾きが 0 に寄る（2ms の窓では床が −50dB 台まで揺れる）ので、最初に床に着いた所で切る
        sel = (t2 > ko + 0.004) & (lv2 < before - 1.0) & (t2 < cut)
        s_rel = slope(t2[sel], lv2[sel])
        cands = rate_candidates(s_rel, b, table)
        per.setdefault(k, {})[b] = {"hold": s_hold, "release": s_rel, "points": int(sel.sum()), "cands": cands}
        log(f"patch {k:2d} block {b}: hold {s_hold if s_hold is None else round(s_hold, 2)} dB/s; release "
            f"{s_rel if s_rel is None else round(s_rel, 1)} dB/s ({int(sel.sum())} points) {cands}")
    out = []
    for k, d in per.items():
        sets = [set(d[b]["cands"]) for b in DECIDE_BLOCKS if b in d and d[b]["cands"]]
        both = set.intersection(*sets) if len(sets) == len(DECIDE_BLOCKS) else set()
        fast = all(d[b]["points"] < MIN_POINTS for b in DECIDE_BLOCKS if b in d)
        holds = [d[b]["hold"] for b in d if d[b]["hold"] is not None]
        log(f"patch {k}: hold max |slope| {max(abs(h) for h in holds):.2f} dB/s; release (RR, KSR) {sorted(both)}"
            + ("; too fast to read" if fast and not both else ""))
        out.append({"key": k, "blocks": {str(b): v for b, v in d.items()}, "release": sorted(both), "fast": fast and not both})
    return out


def model_ksl_diffs(engine):
    """キャリアだけの音（モジュレータは深く沈める）を C.KSL 0〜3 で描いた、押している間の大きさのブロック 4→6 の差。C.MULT ½ と 1 で
    0.01dB の内で同じだったので C.MULT 1 で描く"""
    hold, gap = 1.0, 0.3
    voices = [dict(mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63, "M.DR": 15, "M.SL": 15,
                                    "C.KSL": k}) for k in range(4)]
    song = mf.voice_song(voices, hold, gap)
    rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
    x = np.array(left, dtype=float)
    x = x - np.median(x)
    diffs = {}
    for i in range(4):
        lv = {}
        for j, b in enumerate(mf.KSL_BLOCKS):
            t = mf.HW_LEAD + (i * len(mf.KSL_BLOCKS) + j) * (hold + gap)
            seg = x[int((t + 0.3) * rate):int((t + hold - 0.1) * rate)]
            lv[b] = 10 * np.log10(np.mean(seg ** 2) + 1e-20)
        diffs[i] = lv[6] - lv[4]
    return diffs


def level_at_switch(x, rate, head, floor):
    """押している間に下がるキャリアの、替えた時刻 head での大きさ（dB）、傾き（dB/秒）、点の数、直線からのずれの実効値。
    head の FALL_FROM 秒後から、床の FLOOR_ABOVE dB 上か、始まりの FALL_DEPTH dB 下に着くまでの包絡に直線を当てて、head まで戻す（模型の床は
    デジタルの無音なので、床だけでは止まらない）。点が足りなければ None"""
    t, lv = envelope(x, rate, head + FALL_FROM, head + mf.ROM_HOLD - 0.05)
    w = FALL_SMOOTH
    if len(lv) <= w:
        return None
    # 2ms の実効値は低い音で波の位相につれて揺れ、床の近くで早く切れたり遅く切れたりするので、切る所は均した大きさで決める
    power = np.convolve(10 ** (lv / 10), np.ones(w) / w, mode="same")
    smooth = 10 * np.log10(power + 1e-20)
    below = np.flatnonzero(smooth < max(floor + FLOOR_ABOVE, smooth[w] - FALL_DEPTH))
    n = below[0] if len(below) else len(t)
    if n < FALL_POINTS:
        return None
    c = np.polyfit(t[:n] - head, lv[:n], 1)
    resid = float(np.sqrt(np.mean((lv[:n] - np.polyval(c, t[:n] - head)) ** 2)))
    return float(c[1]), float(c[0]), int(n), resid


def read_cksl(args, log):
    patches = [int(v) for v in args.patches.split(",")]
    rate, x, notes = switch_notes(args.wav, patches, args.primer_msl, args.primer_csl)
    diffs = model_ksl_diffs(args.engine)
    log("model block 4->6: " + " ".join(f"KSL {k} {v:+.2f} dB" for k, v in diffs.items()))
    _, fl = envelope(x, rate, FLOOR_FROM, FLOOR_TO)
    floor = float(np.median(fl))
    lv, slopes, start = {}, {}, {}
    for k, b, head in notes:
        if head is not None:
            seg = x[int((head + LEVEL_FROM) * rate):int((head + LEVEL_TO) * rate)]
            lv.setdefault(k, {})[b] = float(10 * np.log10(np.mean(seg ** 2) + 1e-20))
            t, e = envelope(x, rate, head + LEVEL_FROM, head + LEVEL_TO)
            slopes.setdefault(k, {})[b] = float(np.polyfit(t, e, 1)[0])
            start.setdefault(k, {})[b] = level_at_switch(x, rate, head, floor)
    out = []
    for k in patches:
        d = lv.get(k, {})
        if 4 not in d or 6 not in d:
            log(f"patch {k}: block 4 or 6 not found")
            continue
        obs = d[6] - d[4]
        # キャリアが持続の段で下がる音色（EGT 0）は、下がる速さがブロックで違い（KSR）、平均の大きさの差に混ざる（VRC7 の 3・9 は C.KSL 0 で
        # −10・−7dB に出た）。平らでない音色は、替えた時刻の大きさに戻して比べる
        steep = max(abs(slopes[k][b]) for b in (4, 6))
        if steep > CKSL_FLAT:
            s4, s6 = start[k][4], start[k][6]
            if s4 is None or s6 is None:
                log(f"patch {k:2d}: carrier falls ({steep:.2f} dB/s) and too few points above the floor; not read")
                out.append({"key": k, "levels": {str(b): v for b, v in d.items()}, "diff46": None, "slope": steep, "ksl": None})
                continue
            obs = s6[0] - s4[0]
            ok = [i for i, v in diffs.items() if abs(obs - v) <= KSL_TOL]
            log(f"patch {k:2d}: at the switch " + " ".join(f"b{b} {v[0]:.2f} ({v[1]:.1f} dB/s, {v[2]} points, residual {v[3]:.2f})"
                                                           for b, v in sorted(start[k].items()) if v) + f"; block 4->6 {obs:+.2f} dB; C.KSL {ok}")
            out.append({"key": k, "levels": {str(b): v for b, v in d.items()}, "start": {str(b): v for b, v in start[k].items()},
                        "diff46": obs, "slope": steep, "ksl": ok})
            continue
        ok = [i for i, v in diffs.items() if abs(obs - v) <= KSL_TOL]
        log(f"patch {k:2d}: level " + " ".join(f"b{b} {v:.2f}" for b, v in sorted(d.items())) + f"; block 4->6 {obs:+.2f} dB; "
            + f"C.KSL {ok}")
        out.append({"key": k, "levels": {str(b): v for b, v in d.items()}, "diff46": obs, "slope": steep, "ksl": ok})
    return out


def lfo_song(patches, held):
    """rom_switch_song（ブロック 4、--primer-msl 0・--primer-csl LFO_CSL）と同じ下ごしらえで、TEST の b1 を下ごしらえの間だけ立てる"""
    key = (mf.BLOCK << 1) | (mf.FNUM >> 8)
    primer = op.encode(dict(mf.SWITCH_PRIMER, **{"C.AR": 15, "M.AR": 15, "M.DR": 15, "M.SL": 0, "M.EG": 1,
                                                 "C.DR": 15, "C.SL": LFO_CSL, "C.EG": 1}))
    ev = [(0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF), (0, 0x20, key)]
    t = mf.HW_LEAD
    nominal = []
    for k, h in zip(patches, held):
        pre = round((t - 0.1) * mf.R)
        ev += [(pre, i, v) for i, v in enumerate(primer)] + [(pre, 0x30, 0x00), (pre, 0x10, 0x00), (pre, 0x20, key & ~1), (pre, 0x0F, 0x02)]
        ev.append((round(t * mf.R), 0x20, 0x10 | (key & ~1)))
        sw = round((t + PRIME) * mf.R)
        ev += [(sw, 0x30, k << 4), (sw, 0x10, mf.FNUM & 0xFF), (sw, 0x20, 0x10 | key), (sw, 0x0F, 0x02 if h else 0x00),
               (round((t + PRIME + lf.HOLD) * mf.R), 0x20, key)]
        nominal.append(t + PRIME)
        t += PRIME + lf.HOLD + mf.ROM_GAP
    ev.append((round(t * mf.R), 0x0F, 0x00))
    return mf.write_events(ev, t), nominal


def read_lfo(args, log):
    tokens = args.patches.split(",")
    patches = [int(v.rstrip("h")) for v in tokens]
    held = [v.endswith("h") for v in tokens]
    mod = {int(k): (int(s), int(t)) for k, s, t in (v.split(":") for v in args.mod.split(","))}
    cksl = {int(k): int(s) for k, s in (v.split(":") for v in args.cksl.split(","))} if args.cksl else {}
    rom_json = args.rom_json.split(",")
    song, nominal = lfo_song(patches, held)
    wav = Path(args.out)
    mf.record_if_needed(song, wav, args.port, args.device)
    rate, x = hwcheck.read_wav(str(wav))
    x = np.asarray(x, dtype=float)
    x = x - np.median(x)
    notes = mf.hw_notes_at(x, rate, nominal)
    out = []
    for k, note, h in zip(patches, notes, held):
        d = mf.decided_sets(rom_json, k)
        if note is None or d is None or d[0] is None or k not in mod:
            log(f"patch {k}: skipped ({'note not found' if note is None else 'pair or --mod missing'})")
            continue
        pair, fbs, dms, dcs = d
        mksl, mtl = mod[k]
        lines = lf.strong_lines(x, rate, note[0])
        obs = lf.features(x, rate, note[0], lines)
        base = dict(mf.HOLD_BASE, **{"C.ML": pair[0], "M.ML": pair[1], "M.FB": fbs[0], "M.DM": dms[0], "C.DC": dcs[0],
                                     "M.TL": mtl, "M.KSL": mksl, "C.KSL": cksl.get(k, 0),
                                     "C.DR": 15, "C.SL": LFO_CSL, "C.EG": 1, "C.AM": 0, "C.PM": 0, "M.AM": 0, "M.PM": 0})
        log(f"patch {k}{' (LFO held)' if h else ''}: MULT {pair} FB {fbs[0]} DM {dms[0]} DC {dcs[0]} M.KSL {mksl} M.TL {mtl}; "
            f"lines {[round(f) for f in lines]}")
        log(f"    observed {lf.show(obs)}")
        table = lf.combo_features(args.engine, base, lines)
        if h:
            zero = table[(0, 0, 0, 0)]
            log(f"    model (0, 0, 0, 0) {lf.show(zero)}; mismatch {lf.mismatch(obs, zero):.2f}")
            out.append({"key": k, "held": True, "observed": obs, "mismatch_zero": lf.mismatch(obs, zero)})
            continue
        ok, sets = lf.decide(obs, table, log)
        out.append({"key": k, "observed": obs, "ok": [list(c) for c in ok], "sets": sets})
    return out


# 下ごしらえのキャリアは AR 2 で、替える AR_PRIME 秒に −38dB ほどのアタックの途中に置く。AR 3 ではブロック 6 で −28dB まで上がっていて、
# −24dB を越えるのが替える前か後かで時間が 2 つに分かれた（模型の VRC7 でも分かれた）。モジュレータは持続の段の SL 15（−45dB）に置く。
# AR 0 で黙らせると替えた後に内蔵音色の M.AR で立ち上がり、帰還の強い音では包絡がキャリアの大きさにならなかった。持続の段の
# モジュレータは、替えた後も内蔵音色の EGT・RR だけで動く
AR_PRIMER = {"C.AR": 2, "M.AR": 15, "M.DR": 15, "M.SL": 15, "M.EG": 1}
AR_BLOCKS = (4, 6)
AR_HOLD, AR_GAP = 1.0, 1.0
# −12〜−3dB の区間はエンベロープの数歩分しかなく、替えた瞬間が更新の刻みのどこに当たるかで時間が揺れた（遅い 8 でも 2 回で 30.8・35.9ms）。
# 下ごしらえを短くして始まりを深くし、広い区間で測り、1 音を AR_REPEAT 回鳴らした中央値を取る
AR_PRIME = 0.05
AR_FROM, AR_TO = -24.0, -3.0     # 頂上から測る
AR_PEAK = 0.8                    # 頂上は音の頭からこの秒数の内の包絡の 99.5 パーセンタイル。遅い AR が上がりきる長さ（減衰する音色は頂上の後で下がる）
AR_SMOOTH = 0.0005
AR_LEAD = 0.005
AR_REPEAT = 4
AR_MAJORITY = 3


HILBERT_PAD = 0.05


def hilbert_db(x, rate, a, b):
    """a〜b 秒の解析信号の絶対値（dB）。ブロック 4 の 440Hz では 1ms の実効値が波の位相で揺れるので、包絡で取る。FFT で取ると区間の
    両端がつながり、終わりの大きな音が頭に回り込む（無音の後に立ち上がる区間では、頭で −12dB を越えて見えた）ので、前後に余白を
    付けて計算し、余白を捨てる"""
    pad = int(HILBERT_PAD * rate)
    i0, i1 = int(a * rate), int(b * rate)
    seg = x[max(0, i0 - pad):i1 + pad]
    n = len(seg)
    h = np.zeros(n)
    h[0] = 1
    h[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        h[n // 2] = 1
    env = np.abs(np.fft.ifft(np.fft.fft(seg) * h))
    w = max(1, int(AR_SMOOTH * rate))
    env = np.convolve(env, np.ones(w) / w, mode="same")
    lead = i0 - max(0, i0 - pad)
    env = env[lead:lead + (i1 - i0)]
    return a + np.arange(len(env)) / rate, 20 * np.log10(env + 1e-12)


# OPLL の MULT のレジスタ値ごとの倍率（YM2413B から測った）
MULT_FACTOR = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 12, 12, 15, 15]


def carrier_period(cml, block):
    """F-Num 290 で鳴らすキャリアの 1 周期（秒）"""
    return 1.0 / (2 * lf.UNIT_HZ * MULT_FACTOR[cml] * 2 ** (block - mf.BLOCK))


def period_db(x, rate, a, b, period):
    """a〜b 秒の、1 周期 period の窓で取った実効値（dB。窓の真ん中の時刻）。C.DC 1 の半波の波形は解析信号の包絡が周期ごとに揺れるが、
    1 周期ちょうどの窓の実効値は、周期のある波形なら形によらず揺れない"""
    n = max(1, int(round(period * rate)))
    i0, i1 = max(0, int(a * rate) - n // 2), int(b * rate) + n // 2
    seg = x[i0:i1 + n]
    c = np.concatenate([[0.0], np.cumsum(seg * seg)])
    m = len(seg) - n
    rms = np.sqrt(np.maximum(c[n:n + m] - c[:m], 0) / n)
    t = (i0 + np.arange(m) + n / 2) / rate
    sel = (t >= a) & (t < b)
    return t[sel], 20 * np.log10(rms[sel] + 1e-12)


def envelope_db(x, rate, a, b, period=None):
    return hilbert_db(x, rate, a, b) if period is None else period_db(x, rate, a, b, period)


def crossing_time(x, rate, head, plateau_db, period=None):
    """head の前後から、包絡が AR_FROM と AR_TO（平らな大きさから）を初めて越えるまでの時間の差。period があれば 1 周期の実効値で取る"""
    t, lv = envelope_db(x, rate, head - 0.01, head + AR_PEAK, period)
    lv = lv - plateau_db
    out = []
    for level in (AR_FROM, AR_TO):
        i = np.flatnonzero(lv >= level)
        if len(i) == 0 or i[0] == 0:
            return None
        out.append(t[i[0]])
    return out[1] - out[0]


def plateau(x, rate, head, period=None):
    _, lv = envelope_db(x, rate, head, head + AR_PEAK, period)
    return float(np.percentile(lv, 99.5))


def ar_song(patches, blocks=AR_BLOCKS, truths=()):
    """rom_switch_song と同じ形で、下ごしらえを AR_PRIMER にし、音色・ブロックごとに AR_REPEAT 回鳴らす曲（TEST の b1 を立てて LFO を
    止めたまま）。truths の (C.MULT, C.AR, C.KSR) は、内蔵音色に替える代わりに、ユーザー音色のキャリアの MULT・KSR と AR を書き替える
    音（答えの分かる対照）。(曲, 音の高さを戻した時刻の並び, (番号か truths の組, ブロック) の並び)"""
    primer = op.encode(dict(mf.SWITCH_PRIMER, **AR_PRIMER))
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF)]
    t = mf.HW_LEAD
    nominal, keys = [], []
    for k, b in ((k, b) for k in list(patches) + list(truths) for b in blocks for _ in range(AR_REPEAT)):
        key = (b << 1) | (mf.FNUM >> 8)
        pre = round((t - 0.1) * mf.R)
        ev += [(pre, i, v) for i, v in enumerate(primer)] + [(pre, 0x30, 0x00), (pre, 0x10, 0x00), (pre, 0x20, key & ~1)]
        ev.append((round(t * mf.R), 0x20, 0x10 | (key & ~1)))
        # F-Num 0 の間は音が出ないまま内蔵音色の AR でアタックが進むので、音の高さを AR_LEAD 先に戻して下ごしらえの音（AR 3 で遅い）を
        # 鳴らしてから音色を替える。SPFM の台は書き込みの間がミリ秒の単位で揺れ、同じ時刻に書くと速い AR の時間が 2 回の間で倍ほど違った
        sw = round((t + AR_PRIME) * mf.R)
        lead = sw - round(AR_LEAD * mf.R)
        ev += [(lead, 0x10, mf.FNUM & 0xFF), (lead, 0x20, 0x10 | key)]
        if isinstance(k, tuple):
            # 01h（MULT・KSR）を先に書く。05h までの間は AR 2 のままで、深さはほとんど動かない
            goal = op.encode(dict(mf.SWITCH_PRIMER, **dict(AR_PRIMER, **{"C.ML": k[0], "C.AR": k[1], "C.KR": k[2]})))
            ev += [(sw, 0x01, goal[1]), (sw, 0x05, goal[5])]
        else:
            ev.append((sw, 0x30, k << 4))
        ev.append((round((t + AR_PRIME + AR_HOLD) * mf.R), 0x20, key))
        nominal.append(t + AR_PRIME - AR_LEAD)
        keys.append((k, b))
        t += AR_PRIME + AR_HOLD + AR_GAP
    ev.append((round(t * mf.R), 0x0F, 0x00))
    return mf.write_events(ev, t), nominal, keys


# キーオンの前の間をずらして、エンベロープの更新の刻みに対するキーオンの位置を変える（遅い速さの刻みは 100ms を越える）
AR_PHASES = (0.0, 0.013, 0.029, 0.047, 0.071, 0.097, 0.131, 0.173)
RULER_PHASES = AR_PHASES[:4]     # チップで録る物差し（1 音 1.3 秒かかる）


def model_ar_times(engine, cml, dc=0, blocks=AR_BLOCKS):
    """キャリアだけの音（モジュレータは AR 0）を、C.MULT cml、C.AR 1〜15・C.KSR 0・1 で、キーオンの位置を AR_PHASES だけ変えて描いた、
    AR_FROM から AR_TO までの時間の (最小, 最大)（ブロックごと）。数 ms のアタックでは包絡の立ち上がりが周期の分だけ鈍るので、内蔵音色と
    同じ C.MULT で描く。dc が 1 なら、キャリアを半波（C.DC 1）にして 1 周期の実効値で取る（read_ar と同じ取り方）。描くのに数分かかるので、
    設定と DLL の出どころが同じなら JSON を使い回す"""
    import provenance
    cache = ROOT / "out" / "hw" / "modfit" / f"ar_switch_table_c{cml}{'_dcp' if dc else ''}{'' if blocks == AR_BLOCKS else '_b' + ''.join(map(str, blocks))}.json"
    stamp = [AR_FROM, AR_TO, AR_PEAK, AR_SMOOTH, list(AR_PHASES), list(blocks), provenance.describe(engine)]
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["stamp"] == stamp:
            return {tuple(k): tuple(v) for k, v in saved["table"]}
    out = _render_ar_times(engine, cml, dc, blocks)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"stamp": stamp, "table": [[list(k), list(v)] for k, v in out.items()]}), encoding="utf-8")
    return out


def ar_ruler_song(cml, dc, ars, ksrs, blocks, phases):
    """物差しの曲。キャリアだけの音を C.AR・C.KSR・ブロックごとに、キーオンの位置を phases だけ変えて鳴らす。
    (曲, ((C.AR, C.KSR, ブロック), キーオンの時刻) の並び)"""
    hold, gap = AR_PEAK + 0.2, 0.3
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF)]
    t = mf.HW_LEAD
    notes = []
    for kr in ksrs:
        for ar in ars:
            v = dict(mf.HOLD_BASE, **{"C.ML": cml, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": dc, "M.TL": 63, "M.AR": 0, "C.AR": ar, "C.KR": kr})
            for b in blocks:
                key = (b << 1) | (mf.FNUM >> 8)
                for ph in phases:
                    t += ph
                    pre = round((t - 0.1) * mf.R)
                    ev += [(pre, i, val) for i, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00), (pre, 0x20, key)]
                    ev += [(round(t * mf.R), 0x20, 0x10 | key), (round((t + hold) * mf.R), 0x20, key)]
                    notes.append(((ar, kr, b), t))
                    t += hold + gap
    ev.append((round(t * mf.R), 0x0F, 0x00))
    return mf.write_events(ev, t), notes


def ruler_times(x, rate, notes, heads, cml, dc, count):
    """物差しの音ごとの時間から、(C.AR, C.KSR, ブロック) ごとの (最小, 最大)。count 回とも読めた行だけを残す"""
    times = {}
    for (kb, _), t0 in zip(notes, heads):
        if t0 is None:
            continue
        period = carrier_period(cml, kb[2]) if dc else None
        dt = crossing_time(x, rate, t0, plateau(x, rate, t0, period), period)
        if dt is not None and dt > 0:
            times.setdefault(kb, []).append(dt)
    return {kb: (min(v), max(v)) for kb, v in times.items() if len(v) == count}


def _render_ar_times(engine, cml, dc, blocks):
    song, notes = ar_ruler_song(cml, dc, range(1, 16), (0, 1), blocks, AR_PHASES)
    rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
    x = np.array(left, dtype=float)
    x = x - np.median(x)
    return ruler_times(x, rate, notes, [t for _, t in notes], cml, dc, len(AR_PHASES))


def chip_ar_times(args, cml, dc, ars, blocks):
    """物差しを、測るのと同じ台・同じチップのユーザー音色で録る（<--ruler>_c<C.MULT>.wav）。台の低い音域の特性が、内蔵音色と物差しの
    両方に同じだけ入る（C.MULT ½ のブロック 4 は、模型の物差しより 10〜45% 長く出る）"""
    song, notes = ar_ruler_song(cml, dc, ars, (0, 1), blocks, RULER_PHASES)
    wav = Path(f"{args.ruler}_c{cml}{'_dcp' if dc else ''}.wav")
    mf.record_if_needed(song, wav, args.port, args.device)
    rate, x = hwcheck.read_wav(str(wav))
    x = np.asarray(x, dtype=float)
    x = x - np.median(x)
    heads = mf.hw_notes_at(x, rate, [t for _, t in notes])
    return ruler_times(x, rate, notes, [None if h is None else h[0] for h in heads], cml, dc, len(RULER_PHASES))


def ar_name(k):
    return f"truth (C.MULT, C.AR, C.KSR) {k}" if isinstance(k, tuple) else f"patch {k:2d}"


def read_ar(args, log):
    patches = [int(v) for v in args.patches.split(",")]
    truths = [tuple(int(c) for c in v.split(":")) for v in args.truths.split(",")] if args.truths else []
    blocks = tuple(int(b) for b in args.blocks.split(","))
    song, nominal, keys = ar_song(patches, blocks, truths)
    wav = Path(args.out)
    mf.record_if_needed(song, wav, args.port, args.device)
    rate, x = hwcheck.read_wav(str(wav))
    x = np.asarray(x, dtype=float)
    x = x - np.median(x)
    heads = mf.hw_notes_at(x, rate, nominal)
    rom_json = args.rom_json.split(",")
    cml = {}
    for k in patches:
        d = mf.decided_sets(rom_json, k)
        if d is None or d[0] is None or len(d[3]) != 1:
            raise SystemExit(f"patch {k}: the carrier MULT or DC is not decided in --rom-json")
        # C.DC 1（キャリアが半波）は、解析信号の包絡が周期ごとに大きく揺れて頂上も閾値を越える所も取れない（模型で DC 1 の物差しを描くと、
        # 60 行のうち 6 行しか埋まらなかった。YM2413B の 1・8 は 7〜13ms に散った）。1 周期の実効値で取り、物差しも同じ取り方で描く
        cml[k] = (d[0][0], d[3][0])
    cml.update({v: (v[0], 0) for v in truths})
    if args.ruler:
        lo, hi = (int(v) for v in args.ruler_ars.split("-"))
        tables = {m: chip_ar_times(args, *m, range(lo, hi + 1), blocks) for m in sorted(set(cml.values()))}
        for m, table in tables.items():
            log(f"ruler C.MULT {m[0]} DC {m[1]} (chip):")
            for kr in (0, 1):
                for b in blocks:
                    log(f"    KSR {kr} block {b}: " + " ".join(f"{ar}:{table[(ar, kr, b)][0] * 1000:.2f}-{table[(ar, kr, b)][1] * 1000:.2f}"
                                                               for ar in range(lo, hi + 1) if (ar, kr, b) in table))
    else:
        tables = {m: model_ar_times(args.engine, *m, blocks) for m in sorted(set(cml.values()))}
    times = {}
    for kb, h in zip(keys, heads):
        if h is not None:
            m, dc = cml[kb[0]]
            period = carrier_period(m, kb[1]) if dc else None
            dt = crossing_time(x, rate, h[0], plateau(x, rate, h[0], period), period)
            if dt is not None and dt > 0:
                times.setdefault(kb, []).append(dt)
    per = {}
    for k, b in dict.fromkeys(keys):
        ts = times.get((k, b), [])
        # SPFM の台では書き込みの遅れで、時間が長くも（音色の書き込みが遅れ、下ごしらえの遅いアタックが続く）短くも（F-Num の書き込みが
        # 遅れ、音の出ないままアタックが進む）出る。AR_MAJORITY 回以上が模型の幅に入る値を残す
        cands = sorted((ar, kr) for (ar, kr, bb), (lo, hi) in tables[cml[k]].items() if bb == b and sum(
            np.log2(v / lo) >= -mf.RATE_TOL and np.log2(v / hi) <= mf.RATE_TOL for v in ts) >= AR_MAJORITY)
        per.setdefault(k, {})[b] = cands
        log(f"{ar_name(k)} block {b}: C.MULT {cml[k][0]} DC {cml[k][1]}; {AR_FROM:.0f} -> {AR_TO:.0f} dB in "
            + " ".join(f"{v * 1000:.2f}" for v in ts) + f" ms {cands}")
    out = []
    for k, d in per.items():
        sets = [set(d.get(b, [])) for b in blocks]
        both = sorted(set.intersection(*sets)) if all(sets) else []
        lim = ar_limits(tables[cml[k]], blocks)
        firm = readable_ar(both, lim)
        log(f"{ar_name(k)}: (C.AR, C.KSR) {both}" + (f"; {min(both)[0]} or faster: at or beyond the end of the readable range {lim} (KSR: AR), not decided"
                                                     if both and not firm else ""))
        out.append({"key": k, "blocks": {str(b): v for b, v in d.items()}, "ar": firm, "matched": both})
    return out


def readable_ar(both, lim):
    """候補が全部、読める範囲の端より遅ければそのまま、端か外に 1 つでもあれば空。端より速い音の時間は端の幅と重なるので、端の値だけが
    残っても決まらない（VRC7 の 3 は AR 11・KSR 1 で、読める端の AR 9・KSR 1 だけが残った）"""
    return [] if any(ar >= lim[kr] for ar, kr in both) else list(both)


def ar_limits(table, blocks=AR_BLOCKS):
    """KSR ごとに、模型の時間がどのブロックでも速さとともに縮まり、隣の値と重ならない範囲の上限。そこから上は、時間が縮まらないか
    重なって（AR の KSR 1 のブロック 6 で AR 9 と 12 が同じ 0.46〜0.48ms）、別の値と取り違える"""
    lim = {}
    for kr in (0, 1):
        tops = []
        for b in blocks:
            last = start = None
            for ar in range(1, 16):
                v = table.get((ar, kr, b))
                if v is None:
                    if last is None:
                        continue
                    if ar - start < 3:
                        last = start = None
                        continue
                    break
                if last is not None and v[1] >= table[(last, kr, b)][0]:
                    # 遅い側の頭（離した後の RR 1〜3 など）は模型の時間が崩れて並ばない。上限は速い側の話なので、並びが 3 つ続く前の崩れは
                    # 読み飛ばして数え直す（YMF281 の 13 の RR 5 を、上限 1 の外と出した）
                    if ar - start < 3:
                        last = start = ar
                        continue
                    break
                if start is None:
                    start = ar
                last = ar
            tops.append(last)
        lim[kr] = 0 if None in tops else min(tops)
    return lim


REL_FROM, REL_TO = -3.0, -24.0   # 離す前の大きさから
REL_BLOCKS = (4, 6)
REL_HOLD, REL_GAP = 0.6, 0.5
REL_TIGHT = 1.25


def release_time(x, rate, ko):
    """ko（離した予定の時刻）の前の大きさから、包絡が REL_TO を初めて下回るまでと、その前に最後に REL_FROM より上にいた所との時間の差。
    離す書き込みが遅れても差は変わらない。模型は書き込みのたびに 8 標本が 0 になり（NukedEngine の修正 2）、高い音では離した瞬間に包絡が
    −3dB ほどへこんで戻る（C.MULT 6 で、最初に越えた所から測ると 20% 長く出た）ので、最初に越えた所は使わない"""
    t, lv = hilbert_db(x, rate, ko - 0.3, ko + RELEASE_SPAN)
    lv = lv - float(np.median(lv[t < ko - 0.02]))
    i24 = np.flatnonzero((t > ko - 0.01) & (lv <= REL_TO))
    if len(i24) == 0:
        return None
    above = np.flatnonzero((t > ko - 0.01) & (t < t[i24[0]]) & (lv > REL_FROM))
    if len(above) == 0:
        return None
    return float(t[i24[0]] - t[above[-1]])


def model_rel_times(engine, cml):
    """キャリアだけの音を、C.MULT cml・SL 3・EGT 1 の持続の段から、C.RR 1〜15・C.KSR 0・1 で離した、REL_FROM から REL_TO までの時間の
    (最小, 最大)（離す位置を AR_PHASES だけ変えた。ブロックごと）。設定と DLL の出どころが同じなら JSON を使い回す"""
    import provenance
    cache = ROOT / "out" / "hw" / "modfit" / f"rel_switch_table_c{cml}.json"
    stamp = ["last-above", REL_FROM, REL_TO, REL_HOLD, REL_GAP, AR_SMOOTH, list(AR_PHASES), list(REL_BLOCKS), provenance.describe(engine)]
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["stamp"] == stamp:
            return {tuple(k): tuple(v) for k, v in saved["table"]}
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF)]
    t = mf.HW_LEAD
    notes = []
    for kr in (0, 1):
        for rr in range(1, 16):
            v = dict(mf.HOLD_BASE, **{"C.ML": cml, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63, "M.AR": 0,
                                      "C.DR": 15, "C.SL": 3, "C.EG": 1, "C.RR": rr, "C.KR": kr})
            for b in REL_BLOCKS:
                key = (b << 1) | (mf.FNUM >> 8)
                for ph in AR_PHASES:
                    t += ph
                    pre = round((t - 0.1) * mf.R)
                    ev += [(pre, i, val) for i, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00), (pre, 0x20, key)]
                    ev += [(round(t * mf.R), 0x20, 0x10 | key), (round((t + REL_HOLD) * mf.R), 0x20, key)]
                    notes.append(((rr, kr, b), t + REL_HOLD))
                    t += REL_HOLD + REL_GAP
    ev.append((round(t * mf.R), 0x0F, 0x00))
    song = mf.write_events(ev, t)
    rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
    x = np.array(left, dtype=float)
    x = x - np.median(x)
    times = {}
    for kb, ko in notes:
        dt = release_time(x, rate, ko)
        if dt is not None and dt > 0:
            times.setdefault(kb, []).append(dt)
    out = {kb: (min(v), max(v)) for kb, v in times.items() if len(v) == len(AR_PHASES)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"stamp": stamp, "table": [[list(k), list(v)] for k, v in out.items()]}), encoding="utf-8")
    return out


def read_rel(args, log):
    patches = [int(v) for v in args.patches.split(",")]
    rate, x, notes = switch_notes(args.wav, patches, args.primer_msl, args.primer_csl)
    rom_json = args.rom_json.split(",")
    cml, dc1 = {}, set()
    for k in patches:
        d = mf.decided_sets(rom_json, k)
        if d is None or d[0] is None:
            raise SystemExit(f"patch {k}: the carrier MULT is not decided in --rom-json")
        cml[k] = d[0][0]
        if 1 in d[3]:
            dc1.add(k)     # C.DC 1 の半波は解析信号の包絡で読めない（read_ar は 1 周期の実効値で読むが、rel はその形にしていない）
    # 遅い RR は離してから次の音までに REL_TO に届かず、模型の時間が離す位置で大きく揺れる（0.5〜500ms）。幅の狭い行だけを物差しにする
    tables = {m: {kb: v for kb, v in model_rel_times(args.engine, m).items() if v[1] / v[0] <= REL_TIGHT} for m in sorted(set(cml.values()))}
    per = {}
    for k, b, head in notes:
        if head is None or b not in REL_BLOCKS:
            continue
        dt = release_time(x, rate, head + mf.ROM_HOLD)
        cands = [] if dt is None or dt <= 0 else sorted(
            (rr, kr) for (rr, kr, bb), (lo, hi) in tables[cml[k]].items()
            if bb == b and np.log2(dt / lo) >= -mf.RATE_TOL and np.log2(dt / hi) <= mf.RATE_TOL)
        per.setdefault(k, {})[b] = cands
        log(f"patch {k:2d} block {b}: C.MULT {cml[k]}; {REL_FROM:.0f} -> {REL_TO:.0f} dB in "
            f"{'-' if dt is None else f'{dt * 1000:.2f} ms'} {cands}")
    out = []
    for k, d in per.items():
        sets = [set(d.get(b, [])) for b in REL_BLOCKS]
        both = sorted(set.intersection(*sets)) if all(sets) else []
        lim = ar_limits(tables[cml[k]], REL_BLOCKS)
        beyond = [c for c in both if c[0] > lim[c[1]]]
        firm = both if both and not beyond else []
        if k in dc1:
            log(f"patch {k}: C.DC 1 (half-wave carrier); the envelope cannot be read, not decided")
            out.append({"key": k, "blocks": {str(b): v for b, v in d.items()}, "release": [], "matched": both, "dc1": True})
            continue
        log(f"patch {k}: release (RR, KSR) {both}" + (f"; beyond the readable range {lim} (KSR: RR), not decided" if beyond else ""))
        out.append({"key": k, "blocks": {str(b): v for b, v in d.items()}, "release": firm, "matched": both})
    return out


MDECAY_POINTS = 4
MDECAY_PRIMER = {"M.AR": 15, "M.DR": 0, "M.SL": 15, "M.EG": 1}


def read_mdecay(args, log):
    patches = [int(v) for v in args.patches.split(",")]
    blocks = [int(v) for v in args.blocks.split(",")]
    song, nominal = mf.rom_switch_song(patches, PRIME, mf.ROM_HOLD, blocks=blocks, gap=mf.ROM_GAP, primer_csl=LFO_CSL,
                                       primer_extra=MDECAY_PRIMER)
    mod = {int(k): (int(s), int(t)) for k, s, t in (v.split(":") for v in args.mod.split(","))} if args.mod else {}
    wav = Path(args.out)
    mf.record_if_needed(song, wav, args.port, args.device)
    rate, x = hwcheck.read_wav(str(wav))
    x = np.asarray(x, dtype=float)
    x = x - np.median(x)
    notes = mf.hw_notes_at(x, rate, nominal)
    table = mf.rate_table(args.engine, TABLE)
    out = []
    for i, k in enumerate(patches):
        d = mf.decided_sets(args.rom_json.split(","), k)
        if d is None or d[0] is None:
            log(f"patch {k}: the pair is not decided; skipped")
            continue
        pair, fbs, dms, dcs = d
        kappas = [mod[k][0]] if k in mod else range(4)
        log(f"patch {k}: MULT {pair} FB {fbs} DM {dms} DC {dcs}; " + (f"M.KSL {mod[k][0]} M.TL {mod[k][1]}" if k in mod else "M.KSL, M.TL not given"))
        res = {"key": k, "curves": {}}
        start = {}
        for kappa in kappas:
            shapes, deep = {}, []
            for j, b in enumerate(blocks):
                note = notes[i * len(blocks) + j]
                if note is None:
                    log(f"    block {b}: note not found")
                    continue
                grid = mf.render_grid(args.engine, [pair], fbs=fbs, block=b, mksl=kappa, dms=dms, dcs=dcs)
                curve, shown = {}, []
                for a in MDECAY_STARTS:
                    if note[0] + a + mf.SPAN > note[1] - 0.01:
                        break
                    v = mf.line_vector(x, rate, note[0] + a, mf.unit_of(b))
                    sc = sorted(((mf.distance(v, g), cb[5]) for cb, g in grid.items()), key=lambda s: s[0])
                    tls = sorted({tl for e, tl in sc if e <= sc[0][0] + mf.TIE})
                    seen = sc[0][0] <= mf.FIT_MAX
                    fit = seen and max(tls) < 63
                    base = mod[k][1] if k in mod else 0
                    curve[round(a + mf.SPAN / 2, 3)] = ([tl - base for tl in tls] if fit else [], round(sc[0][0], 2))
                    if seen:
                        deep.append(min(tls) - base)
                    shown.append(f"{a + mf.SPAN / 2:.2f}:" + (f"{np.mean(tls) - base:.1f}" if fit else f">={min(tls) - base}" if seen
                                                              else f"({sc[0][1]} err {sc[0][0]:.1f})"))
                log(f"    KSL {kappa} block {b}: {'L' if k in mod else 'TL'} " + " ".join(shown))
                res["curves"][f"{kappa}/{b}"] = {str(t): c for t, c in curve.items()}
                shapes[b] = mf.decay_shape(curve)
                pts = [(t, float(np.mean(tls))) for t, (tls, _) in curve.items() if tls]
                if k not in mod and len(pts) >= MDECAY_POINTS:
                    errs = [e for tls, e in curve.values() if tls]
                    start.setdefault(kappa, {})[b] = (float(np.polyfit(*zip(*pts), 1)[1]), float(np.median(errs)))
            if k in mod:
                # 段の止まる高さ（プラトー）は最後の 2 点で見る（mf.decay_shape）。下がりながら格子の天井（TL 63）に着いた音は、見えた最大から
                # SL の下限だけが出る。天井に着いた窓の、合う TL の集合の下の端（モジュレータが見えないほど深いこと）も下限に数える
                res["sl"], res["cands"] = mf.eg_decide(shapes, table, log) if any(s[3] is not None for s in shapes.values()) else (None, [])
                if not isinstance(res["sl"], list) and deep:
                    res["sl_min"] = int(np.ceil((max(deep) - 1) / 4))
                    log(f"    the modulator goes at least {max(deep)} TL steps down: SL >= {res['sl_min']}")
        if k not in mod:
            # 正しい KSL なら、KSL を除いた TL は替えた時刻にブロックによらず同じ（下がる速さが KSR でブロックごとに違っても）
            ok = []
            for kappa, d0 in sorted(start.items()):
                v = [x0 for x0, _ in d0.values()]
                fits = len(v) >= 2 and len(v) == max(len(d1) for d1 in start.values()) and max(v) - min(v) <= mf.KSL_TL0_TOL
                ok += [kappa] if fits else []
                log(f"    KSL {kappa}: TL at the switch " + "; ".join(f"block {b} {x0:.1f} (err {e:.2f})" for b, (x0, e) in d0.items()) + (" <-" if fits else ""))
            log(f"    KSL {ok}")
            res["ksl"] = ok
        out.append(res)
    return out


def pair_switch_song(patches, msl=0, csl=LFO_CSL, mar=None, prime=PRIME):
    """lfofit.pair_song を切り替えの形にした曲。音色ごとに、LFO を動かした音（替えるのと同時に TEST の b1 を戻す）と、b1 を立てたまま
    止めた音を続けて鳴らす。下ごしらえは、キャリアを SL csl、モジュレータを SL msl の持続の段に置く。mar があれば、モジュレータは持続の段で
    なく AR mar のアタックの途中に置く（内蔵音色の M.AR が 0 なら、その大きさで止まる。YMF281 の 14）。離すときは 30h を 0 に戻し、
    下ごしらえのユーザー音色（RR 15）で速く消す（切り替えてもエンベロープは続く）。(曲, 替えた時刻の並び（動かした音、止めた音の順）)"""
    key = (mf.BLOCK << 1) | (mf.FNUM >> 8)
    modulator = {"M.AR": 15, "M.DR": 15, "M.SL": msl, "M.EG": 1} if mar is None else {"M.AR": mar}
    primer = op.encode(dict(mf.SWITCH_PRIMER, **modulator, **{"C.AR": 15, "C.DR": 15, "C.SL": csl, "C.EG": 1}))
    ev = [(0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF), (0, 0x20, key)]
    t = mf.HW_LEAD
    nominal = []
    for k in patches:
        for lfo in (True, False):
            pre = round((t - 0.1) * mf.R)
            ev += [(pre, i, v) for i, v in enumerate(primer)] + [(pre, 0x30, 0x00), (pre, 0x10, 0x00), (pre, 0x20, key & ~1), (pre, 0x0F, 0x02)]
            ev.append((round(t * mf.R), 0x20, 0x10 | (key & ~1)))
            sw = round((t + prime) * mf.R)
            off = round((t + prime + lf.PAIR_HOLD) * mf.R)
            ev += [(sw, 0x30, k << 4), (sw, 0x10, mf.FNUM & 0xFF), (sw, 0x20, 0x10 | key)]
            if lfo:
                ev.append((sw, 0x0F, 0x00))
            ev += [(off, 0x30, 0x00), (off, 0x20, key)]
            nominal.append(t + prime)
            t += prime + lf.PAIR_HOLD + lf.PAIR_GAP
    ev.append((round(t * mf.R), 0x0F, 0x00))
    return mf.write_events(ev, t), nominal


def read_lfodecay(args, log):
    patches = [int(v) for v in args.patches.split(",")]
    truths = {}
    for v in (args.truth or "").split(","):
        if v:
            k, bits = v.split(":")
            truths[int(k)] = tuple(int(c) for c in bits)
    rom_json = args.rom_json.split(",")
    items = []
    for k in patches:
        d = mf.decided_sets(rom_json, k)
        if d is None or d[0] is None:
            raise SystemExit(f"patch {k}: the pair is not decided in --rom-json")
        items.append((f"patch {k}", d, truths.get(k)))
    song, nominal = pair_switch_song(patches, args.primer_msl, args.primer_csl, args.primer_mar, args.prime)
    if args.peak_below:
        lf.PEAK_BELOW = args.peak_below
    wav = Path(args.out)
    mf.record_if_needed(song, wav, args.port, args.device)
    rate, x = hwcheck.read_wav(str(wav))
    return lf.decay_run(np.asarray(x, dtype=float), rate, nominal, items, args.engine, log)


def main(argv=None):
    ap = argparse.ArgumentParser(description="切り替えの形の録音から、キャリアの離した後の速さ・C.KSL・AM・VIB・AR を読む")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rr = sub.add_parser("rr")
    ck = sub.add_parser("cksl")
    for p in (rr, ck):
        p.add_argument("--wav", required=True)
        p.add_argument("--patches", required=True)
        p.add_argument("--primer-msl", type=int, required=True)
        p.add_argument("--primer-csl", type=int, required=True)
        p.add_argument("--json")
    ck.add_argument("--engine", required=True)
    lo = sub.add_parser("lfo")
    lo.add_argument("--rom-json", required=True)
    lo.add_argument("--mod", required=True, help="番号:M.KSL:M.TL を , で並べる")
    lo.add_argument("--cksl", help="番号:C.KSL を , で並べる（省いた番号は 0）")
    lo.add_argument("--engine", required=True)
    lo.add_argument("--port", required=True)
    lo.add_argument("--device", required=True)
    lo.add_argument("--out", required=True)
    lo.add_argument("--patches", required=True, help="番号を , で並べる。h を付けた番号は LFO を止めたまま鳴らす")
    lo.add_argument("--json")
    ar = sub.add_parser("ar")
    for a in ("--rom-json", "--engine", "--port", "--device", "--out", "--patches"):
        ar.add_argument(a, required=True)
    ar.add_argument("--blocks", default=",".join(map(str, AR_BLOCKS)))
    ar.add_argument("--truths", help="答えの分かる音（C.MULT:C.AR:C.KSR を , で並べる）")
    ar.add_argument("--ruler", help="模型の代わりに、物差しを --port のチップで録る WAV の頭（_c<C.MULT>.wav が付く）")
    ar.add_argument("--ruler-ars", default="5-12", help="物差しに入れる C.AR の範囲")
    ar.add_argument("--json")
    ld = sub.add_parser("lfodecay")
    for a in ("--rom-json", "--engine", "--port", "--device", "--out", "--patches"):
        ld.add_argument(a, required=True)
    ld.add_argument("--truth", help="対照の 番号:4 桁（C.AM C.VIB M.AM M.VIB）を , で並べる")
    ld.add_argument("--primer-msl", type=int, default=0)
    ld.add_argument("--primer-csl", type=int, default=LFO_CSL)
    ld.add_argument("--primer-mar", type=int, help="下ごしらえのモジュレータを、持続の段でなくこの AR のアタックの途中に置く")
    ld.add_argument("--prime", type=float, default=PRIME)
    ld.add_argument("--peak-below", type=float, help="lfofit.PEAK_BELOW の代わり（速く下がるキャリアの窓を入れる）")
    ld.add_argument("--json")
    rl = sub.add_parser("rel")
    for a in ("--wav", "--patches", "--rom-json", "--engine"):
        rl.add_argument(a, required=True)
    rl.add_argument("--primer-msl", type=int, required=True)
    rl.add_argument("--primer-csl", type=int, required=True)
    rl.add_argument("--json")
    md = sub.add_parser("mdecay")
    for a in ("--rom-json", "--engine", "--port", "--device", "--out", "--patches"):
        md.add_argument(a, required=True)
    md.add_argument("--blocks", default=",".join(map(str, mf.KSL_BLOCKS)))
    md.add_argument("--mod", help="番号:M.KSL:M.TL を , で並べる（省いた番号は KSL 0〜3 の TL をそのまま出す）")
    md.add_argument("--json")
    args = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    out = {"rr": read_rr, "cksl": read_cksl, "lfo": read_lfo, "ar": read_ar, "rel": read_rel, "lfodecay": read_lfodecay,
           "mdecay": read_mdecay}[args.cmd](args, log)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
