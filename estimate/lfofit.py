"""内蔵音色の AM・VIB（キャリアとモジュレータ）を、LFO を動かして録った持続の音の揺れから当てる。

    py estimate/lfofit.py truth --seed S --truths 1,...,8 --engine DLL                       # 模型の乱数の正解で確かめる
    py estimate/lfofit.py hwtruth --seed S --truths 1,...,12 --engine DLL --port COMn --device N --out REC.wav
    py estimate/lfofit.py rom --rom-json A.json,B.json --engine DLL --port COMn --device N --out REC.wav [--patches 1,...]
    py estimate/lfofit.py dtruth --seed S --truths 1,...,8 --engine DLL                      # 減衰する乱数の正解（模型）
    py estimate/lfofit.py hwdtruth --seed S --truths 1,...,8 --engine DLL --port COMn --device N --out REC.wav
    py estimate/lfofit.py romdecay --rom-json A.json,B.json --engine DLL --port COMn --device N --out REC.wav [--patches 2,3,...]

音は lfo_song の形で鳴らす（キーオンと同時に TEST の b1 を戻し、LFO の位相の組を毎回そろえる）。

揺れの量は、LFO の位相に依らない深さで取る（窓 T0〜T1 秒）:
- 全体の大きさ（10ms ごとの実効値、dB）の 3.699Hz の正弦波成分の山と谷の差（主にキャリアの AM）
- 強い線ごとの大きさ（同期検波、dB）から全体の大きさを引いたものの 3.699Hz の山と谷の差（モジュレータの AM は線の配分を揺らす）
- 強い線ごとの瞬時の周波数（セント）の 6.069Hz の山と谷の差（VIB。キャリアとモジュレータの VIB で、線ごとの揺れの並びが変わる）
キャリアかモジュレータかは、決まった値のユーザー音色に (C.AM, C.VIB, M.AM, M.VIB) の 16 通りを立てて模型で同じ形に描き、同じ量を比べて分ける。

減衰する音（dtruth・hwdtruth・romdecay）は、音ごとに LFO を動かした音と b1 を立てて止めた音を続けて鳴らし（pair_song）、
2 つの差で減衰を消す。AM の 2 周期の窓をずらして並べ、窓ごとに、止めた音の線から当てた実効の TL（TL_OFF はモジュレータが消えた音）で
16 通りを平らなエンベロープで描いて比べる。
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
F_AM, F_VIB = 3.699, 6.069
T0, T1 = 1.0, 4.5
HOLD, GAP = 5.0, 0.6
N_LINES = 5
COMBOS = [(ca, cv, ma, mv) for ca in (0, 1) for cv in (0, 1) for ma in (0, 1) for mv in (0, 1)]
TOL = {"level": 0.6, "shape": 1.0, "vib": 4.0}     # 量ごとの許す差（dB、dB、セント）。確かめの組で見直す
BEST_MAX = 3.0


def sine_pp(t, y, f):
    """y(t) の 1 次の傾きを除いた後の、周波数 f の正弦波成分の山と谷の差"""
    A = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), t, np.ones_like(t)])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return 2 * float(np.hypot(c[0], c[1]))


def features(x, rate, t0, lines):
    """t0 から T0〜T1 秒の、全体の大きさの AM、線ごとの配分の AM、線ごとの VIB（lines は線の周波数 Hz の並び）"""
    a, b = int((t0 + T0) * rate), int((t0 + T1) * rate)
    w = int(0.01 * rate)
    blocks = x[a:b][: (b - a) // w * w].reshape(-1, w)
    lv = 20 * np.log10(np.sqrt(np.mean(blocks ** 2, axis=1)) + 1e-12)
    tl = (a + (np.arange(len(lv)) + 0.5) * w) / rate
    level = sine_pp(tl, lv, F_AM)
    shape, vib = [], []
    tt = np.arange(a, b) / rate
    for f in lines:
        n = max(8, int(round(4 * rate / f)))
        z = x[a:b] * np.exp(-2j * np.pi * f * tt)
        c = np.concatenate([[0], np.cumsum(z)])
        starts = np.arange(0, len(z) - n, max(1, n // 2))
        zz = (c[starts + n] - c[starts]) / n
        tc = (a + starts + n / 2) / rate
        amp = 20 * np.log10(np.abs(zz) + 1e-12)
        shape.append(sine_pp(tc, amp - np.interp(tc, tl, lv), F_AM))
        fi = np.gradient(np.unwrap(np.angle(zz)), tc) / (2 * np.pi)
        vib.append(sine_pp(tc, 1200 * np.log2(np.maximum(f + fi, 1e-3) / f), F_VIB))
    return {"level": level, "shape": shape, "vib": vib}


def strong_lines(x, rate, t0):
    """t0 + T0 からの線の大きさ（modfit.line_vector）の強い N_LINES 本の周波数"""
    vec = mf.line_vector(x, rate, t0 + T0)
    order = [int(i) for i in np.argsort(-np.nan_to_num(vec, nan=-99))[:N_LINES]]
    return [mf.folded((i + 1) * mf.UNIT) for i in order]


def lfo_song(voices, hold=HOLD, held=()):
    """音（dict はユーザー音色、int は内蔵音色の番号）を ch0・ブロック 4・F-Num 290・音量 0 で hold 秒ずつ鳴らす。音の前に TEST の b1 を立てて
    LFO を止め、キーオンと同時に戻す（戻すと決まった状態からやり直す）。AM と VIB の位相の組が毎回同じになり、模型でも同じ書き込みで
    描ける。LFO を動かしたままだと位相の組が描くたびに違い、モジュレータの AM による線の位相の揺れが VIB の量に違って混ざった（模型の正解で、
    同じ音色の VIB の量が 0.7〜10 セントと 14〜54 セントに分かれた）。held の番号の音は b1 を立てたまま鳴らす"""
    key = (mf.BLOCK << 1) | (mf.FNUM >> 8)
    ev = [(0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF), (0, 0x30, 0x00), (0, 0x20, key)]
    t = mf.HW_LEAD
    nominal = []
    for j, v in enumerate(voices):
        pre = round((t - 0.1) * R)
        if isinstance(v, dict):
            ev += [(pre, i, val) for i, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
        else:
            ev += [(pre, 0x30, v << 4)]
        ev.append((pre, 0x0F, 0x02))
        if j not in held:
            ev.append((round(t * R), 0x0F, 0x00))
        ev += [(round(t * R), 0x20, 0x10 | key), (round((t + hold) * R), 0x20, key)]
        nominal.append(t)
        t += hold + GAP
    return mf.write_events(ev, t), nominal


def with_bits(base, combo):
    ca, cv, ma, mv = combo
    return dict(base, **{"C.AM": ca, "C.PM": cv, "M.AM": ma, "M.PM": mv})


def combo_features(engine, base, lines):
    """base に 16 通りの AM・VIB を立てて模型で描き、通りごとの揺れの量"""
    song, nominal = lfo_song([with_bits(base, c) for c in COMBOS])
    rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
    x = np.array(left, dtype=float)
    x = x - np.median(x)
    return {c: features(x, rate, t, lines) for c, t in zip(COMBOS, nominal)}


def mismatch(a, b):
    """2 つの揺れの量の、許す差で割った差の最大"""
    worst = abs(a["level"] - b["level"]) / TOL["level"]
    for u, v in zip(a["shape"], b["shape"]):
        worst = max(worst, abs(u - v) / TOL["shape"])
    for u, v in zip(a["vib"], b["vib"]):
        worst = max(worst, abs(u - v) / TOL["vib"])
    return worst


def decide(observed, table, log):
    """observed に許す差の内で合う通りの集合と、ビットごとの値の集合"""
    scores = sorted((mismatch(observed, f), c) for c, f in table.items())
    # 模型どうしでも、曲の中の位置で前の音の状態が違い、正解の通りの差が 1.3〜2.3 になった（次点は 3 以上）。最良が BEST_MAX 以内なら、
    # 最良から 1 以内の通りを残す
    ok = [c for s, c in scores if s <= scores[0][0] + 1.0] if scores[0][0] <= BEST_MAX else []
    names = ["C.AM", "C.VIB", "M.AM", "M.VIB"]
    sets = {n: sorted({c[i] for c in ok}) for i, n in enumerate(names)}
    log(f"    best {scores[0][1]} mismatch {scores[0][0]:.2f}; next {scores[1][1]} {scores[1][0]:.2f}; within tolerance {ok}")
    log("    " + " ".join(f"{n} {sets[n]}" for n in names))
    return ok, sets


def show(f):
    return (f"level {f['level']:.2f} dB; shape " + " ".join(f"{v:.2f}" for v in f["shape"]) + " dB; vib "
            + " ".join(f"{v:.1f}" for v in f["vib"]) + " cents")


def lfo_truth(seed, k):
    """確かめに使う乱数のユーザー音色。持続は平ら、AM・VIB は乱数、TL は側帯が見える 8〜40"""
    rng = random.Random(f"lfofit-{seed}-{k}")
    return dict(mf.HOLD_BASE, **{"C.ML": rng.choice(mf.MULTS), "M.ML": rng.choice(mf.MULTS), "M.FB": rng.randrange(8),
                                 "M.DM": rng.randrange(2), "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 41),
                                 "C.AM": rng.randrange(2), "C.PM": rng.randrange(2), "M.AM": rng.randrange(2), "M.PM": rng.randrange(2)})


WIN_AM = 2 / F_AM               # AM の 2 周期。周期の整数倍の窓では、正弦波の大きさが LFO の位相に依らない
WIN_VIB = 3 / F_VIB
WIN_STEP = 1 / F_AM
WIN_FIRST = 0.05
PAIR_HOLD, PAIR_GAP = 5.0, 1.0
# 止めた音の窓の全体の大きさが、雑音の床から ABOVE_FLOOR 上で、音の最大から PEAK_BELOW 下までの窓だけを使う（模型の無音は 0 で床が
# 効かない）。床は帯域全体の 10ms ごとの大きさで、線は 110Hz ほどの帯域で測るので、線の雑音は床より 20dB 余り小さい（帯域の比から。**推測**）
ABOVE_FLOOR = 15.0
PEAK_BELOW = 25.0
LINE_MIN = -30.0                # 窓の線は、その窓の最大の線からこれだけ下までの、強い N_LINES 本
UNIT_HZ = mf.FNUM * mf.FS_CHIP / 2 ** (20 - mf.BLOCK)
# 格子の「TL 64」は、モジュレータの AR を 0 にした音（エンベロープが最大の減衰に留まる）。減衰しきったモジュレータの実効の TL は 63 を
# 越え、TL 63 の格子では側帯が残って線の当てはめの誤差が 17〜141 になった（模型の乱数の正解）
TL_OFF = 64


def grid_voice(base, c, m, fb, dm, dc, tl):
    v = dict(base, **{"C.ML": c, "M.ML": m, "M.FB": fb, "M.DM": dm, "C.DC": dc, "M.TL": min(tl, 63)})
    if tl == TL_OFF:
        v["M.AR"] = 0
    return v


def voice_vectors(engine, voices):
    """ユーザー音色の並びを modfit.song_vectors と同じ形で描き、線の大きさを同じ順で返す（song_vectors は格子の値しか振れない）"""
    key = (mf.BLOCK << 1) | (mf.FNUM >> 8)
    w = vgm.Writer("YM2413", 3579545)
    w.write(0x0F, 0x02)
    w.write(0x10, mf.FNUM & 0xFF)
    w.write(0x30, 0x00)
    starts, t = [], 0
    for p in voices:
        for i, v in enumerate(op.encode(p)):
            w.write(i, v)
        w.write(0x20, 0x10 | key)
        starts.append(t)
        w.wait(round(mf.NOTE * R))
        w.write(0x20, key)
        w.wait(round(mf.GAP * R))
        t += round((mf.NOTE + mf.GAP) * R)
    rate, left, _ = vgm2wav.render(vgm.read(w.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
    x = np.array(left, dtype=float)
    return [mf.line_vector(x, rate, s / R + mf.MEASURE) for s in starts]


def decay_grid(engine, pair, fbs, dms, dcs):
    """組の格子（TL 0〜63）に、モジュレータを鳴らさない TL_OFF を足す"""
    grid = mf.render_grid(engine, [pair], fbs=fbs, dms=dms, dcs=dcs)
    keys = [(pair[0], pair[1], fb, dm, dc, TL_OFF) for fb in fbs for dm in dms for dc in dcs]
    grid.update(zip(keys, voice_vectors(engine, [grid_voice(mf.HOLD_BASE, *k) for k in keys])))
    return grid


def flat_vector(x, rate, t0):
    """t0 から modfit.SPAN 秒の線の大きさを、窓の中の減衰を割り戻してから測る。line_vector はうなりの 1 周期に並べた窓のパワーを平均して
    うなりの交差の項を消すが、窓の中で音が減ると消えず、模型の平らな音と合わなくなった（模型の乱数の正解で誤差 6〜19）。
    減衰は 10ms ごとの大きさ（dB）に当てた直線で割り戻す。エンベロープの減衰は dB で直線なので、全部の線に共通の倍率になる"""
    a = int(t0 * rate)
    n = int((mf.SPAN + 0.01) * rate)
    seg = x[a:a + n].copy()
    w = int(0.01 * rate)
    k = len(seg) // w
    lv = 20 * np.log10(np.sqrt(np.mean(seg[:k * w].reshape(k, w) ** 2, axis=1)) + 1e-12)
    tc = (np.arange(k) + 0.5) * w
    slope, icpt = np.polyfit(tc, lv, 1)
    seg /= 10 ** ((slope * np.arange(len(seg)) + icpt) / 20)
    return mf.line_vector(seg, rate, 0.0)


def pair_song(voices, hold=PAIR_HOLD, gap=PAIR_GAP):
    """音ごとに、LFO を動かした音（lfo_song と同じく、キーオンと同時に b1 を戻す）と、b1 を立てたまま LFO を止めた音を続けて鳴らす。
    止めた音は、同じエンベロープの減衰を持ち AM・VIB だけが無い物差しで、差を取ると減衰が消える（b1 の間、AM は減衰 0、VIB は揺れの
    中心で止まる）。返すのは曲と、音ごとの予定の頭の時刻（動かした音、止めた音の順）。
    離すときは解放を速くする（ユーザー音色は RR を 15 に書き換え、内蔵音色は RR 15 のユーザー音色 DAMP に切り替える。切り替えても
    エンベロープは続く）。RR の遅い音は間隔の内に消えきらず、次の音と区間がつながって頭が見つからなかった"""
    key = (mf.BLOCK << 1) | (mf.FNUM >> 8)
    damp = op.encode(mf.HOLD_BASE | {"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63})
    ev = [(0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF), (0, 0x30, 0x00), (0, 0x20, key)]
    ev += [(0, i, val) for i, val in enumerate(damp)]
    t = mf.HW_LEAD
    nominal = []
    for v in voices:
        for lfo in (True, False):
            pre, on, off = round((t - 0.1) * R), round(t * R), round((t + hold) * R)
            if isinstance(v, dict):
                ev += [(pre, i, val) for i, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
                fast = op.encode(dict(v, **{"M.RR": 15, "C.RR": 15}))
                ev += [(off, 6, fast[6]), (off, 7, fast[7])]
            else:
                ev += [(pre, 0x30, v << 4), (off, 0x30, 0x00)]
            ev.append((pre, 0x0F, 0x02))
            if lfo:
                ev.append((on, 0x0F, 0x00))
            ev += [(on, 0x20, 0x10 | key), (off, 0x20, key)]
            nominal.append(t)
            t += hold + gap
    ev.append((round(t * R), 0x0F, 0x00))
    return mf.write_events(ev, t), nominal


def tracks(x, rate, start, dur, freqs):
    """標本 start から dur 秒の、10ms ごとの全体の大きさ（dB）と、線ごとの (時刻, 全体の大きさに対する線の大きさ dB, 瞬時の周波数の
    ずれ セント)。時刻は start から。線は単位（220Hz）の 2 周期の窓で同期検波する（格子の上の線どうしが漏れない）"""
    b = start + int(dur * rate)
    w = int(0.01 * rate)
    k = (b - start) // w
    lv = 20 * np.log10(np.sqrt(np.mean(x[start:start + k * w].reshape(k, w) ** 2, axis=1)) + 1e-12)
    tl = (np.arange(k) + 0.5) * w / rate
    n = int(round(2 * rate / UNIT_HZ))
    tt = np.arange(b - start) / rate
    out = {}
    for f in freqs:
        z = x[start:b] * np.exp(-2j * np.pi * f * tt)
        c = np.concatenate([[0], np.cumsum(z)])
        s = np.arange(0, len(z) - n, n // 2)
        zz = (c[s + n] - c[s]) / n
        tc = (s + n / 2) / rate
        fi = np.gradient(np.unwrap(np.angle(zz)), tc) / (2 * np.pi)
        out[f] = (tc, 20 * np.log10(np.abs(zz) + 1e-12) - np.interp(tc, tl, lv), 1200 * np.log2(np.maximum(f + fi, 1e-3) / f))
    return tl, lv, out


def sine_amp(t, y, f, a, b):
    """[a, b) の y(t) の、定数を除いた周波数 f の正弦波成分の山と谷の差。1 次の傾きは除かない（短い窓では正弦波と傾きが分けられず、
    LFO の位相で量が変わる。差を取った音には減衰の傾きが残らない）"""
    sel = (t >= a) & (t < b)
    t, y = t[sel], y[sel]
    A = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return 2 * float(np.hypot(c[0], c[1]))


def window_features(on, off, c, lines):
    """窓の中心 c（キーオンから秒）の揺れの量。on・off は tracks の結果。off が None なら on だけで測る（模型の平らな音。止めた音は
    一定なので、差を取るのと同じ）"""
    tl, lv, tr = on
    if off is not None:
        lv = lv - off[1]
    a, b = c - WIN_AM / 2, c + WIN_AM / 2
    av, bv = c - WIN_VIB / 2, c + WIN_VIB / 2
    level = sine_amp(tl, lv, F_AM, a, b)
    shape, vib = [], []
    for f in lines:
        tc, amp, cents = tr[f]
        if off is not None:
            amp, cents = amp - off[2][f][1], cents - off[2][f][2]
        shape.append(sine_amp(tc, amp, F_AM, a, b))
        vib.append(sine_amp(tc, cents, F_VIB, av, bv))
    return {"level": level, "shape": shape, "vib": vib}


def centers(hold):
    c, out = WIN_FIRST + WIN_AM / 2, []
    while c + WIN_AM / 2 <= hold - 0.05:
        out.append(round(c, 4))
        c += WIN_STEP
    return out


def floor_db(x, rate):
    """録音の雑音の床（10ms ごとの大きさの下から 10%）"""
    w = int(0.01 * rate)
    k = len(x) // w
    return float(np.percentile(20 * np.log10(np.sqrt(np.mean(x[:k * w].reshape(k, w) ** 2, axis=1)) + 1e-12), 10))


def decay_plan(x, rate, off_on, grid, floor, hold, log):
    """止めた音の窓ごとに、模型の格子 grid（{(c, m, fb, dm, dc, tl): 線の大きさ}）から最良の組（実効の TL を含む）と、強い線を選ぶ。
    全体の大きさが床から ABOVE_FLOOR 上に無いか、音の最大から PEAK_BELOW より下がった窓から後は使わない"""
    s = int(round(off_on * rate))
    tl, lv, _ = tracks(x, rate, s, hold, [])
    low = max(floor + ABOVE_FLOOR, float(lv.max()) - PEAK_BELOW)
    cand = []
    for c in centers(hold):
        sel = (tl >= c - WIN_AM / 2) & (tl < c + WIN_AM / 2)
        if lv[sel].min() < low:
            break
        vec = flat_vector(x, rate, off_on + c - mf.SPAN / 2)
        scores = sorted(((mf.distance(vec, g), cb) for cb, g in grid.items()), key=lambda e: e[0])
        order = [int(i) for i in np.argsort(-np.nan_to_num(vec, nan=-99))[:N_LINES] if vec[i] > LINE_MIN]
        cand.append((c, scores[0], [mf.folded((i + 1) * mf.UNIT) for i in order]))
    # 線は、窓の全体で全体の大きさから LINE_MIN 以内に残るものだけを使う。窓の真ん中で選ぶと、モジュレータが窓の中で消えていく窓で
    # 消えかけの側帯の線が入り、配分の揺れが 17dB と出てどの通りとも合わなかった（模型の乱数の正解）
    _, _, tr = tracks(x, rate, s, hold, sorted({f for _, _, ls in cand for f in ls}))
    rows = []
    for c, (e, cb), ls in cand:
        keep = [f for f in ls if tr[f][1][(tr[f][0] >= c - WIN_AM / 2) & (tr[f][0] < c + WIN_AM / 2)].min() >= LINE_MIN]
        rows.append({"c": c, "combo": cb, "err": e, "lines": keep})
    log("    windows: " + "; ".join(f"{r['c']:.2f}s TL {r['combo'][5]} err {r['err']:.1f} lines {len(r['lines'])}" for r in rows))
    return rows


def model_table(engine, rows, base):
    """窓ごとに、その窓の組（実効の TL）で base に 16 通りの AM・VIB を立てて平らなエンベロープで描き、{窓の番号: {通り: 揺れの量}}。
    同じ組の窓は 1 回の描画で測る"""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(tuple(r["combo"]), []).append(i)
    table = {}
    for combo, idx in groups.items():
        voice = grid_voice(base, *combo)
        hold = max(rows[i]["c"] for i in idx) + WIN_AM / 2 + 0.05
        # 模型でも止めた音を描いて差を取り、録音と同じ測り方にする。止めた音は一定ではなく、動かした音だけで測ると、模型の乱数の正解
        # （m2 の 7。MULT (5, 4)・FB 7）で正解の差の最大が 5.89 になった（差を取ると 0.31）。24.9kHz より上から格子の 4.1Hz 隣に
        # 折り返る線とのうなりが 3.7Hz の窓に漏れる、と見る（**推測**）
        song, nominal = lfo_song([with_bits(voice, cb) for cb in COMBOS] + [with_bits(voice, (0, 0, 0, 0))], hold, held={len(COMBOS)})
        rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
        x = np.array(left, dtype=float)
        x = x - np.median(x)
        freqs = sorted({f for i in idx for f in rows[i]["lines"]})
        tr_off = tracks(x, rate, int(round(nominal[-1] * rate)), hold, freqs)
        for cb, t in zip(COMBOS, nominal):
            tr = tracks(x, rate, int(round(t * rate)), hold, freqs)
            for i in idx:
                table.setdefault(i, {})[cb] = window_features(tr, tr_off, rows[i]["c"], rows[i]["lines"])
    return table


def decay_fit(x, rate, on, off, rows, table, log):
    """窓ごとに、動かした音と止めた音の差の揺れの量を模型の 16 通りと比べ、{通り: 窓ごとの差（許す差で割った最大）}"""
    freqs = sorted({f for r in rows for f in r["lines"]})
    hold = max(r["c"] for r in rows) + WIN_AM / 2 + 0.01
    tr_on = tracks(x, rate, int(round(on * rate)), hold, freqs)
    tr_off = tracks(x, rate, int(round(off * rate)), hold, freqs)
    per = {cb: [] for cb in COMBOS}
    obs_all = []
    for i, r in enumerate(rows):
        obs = window_features(tr_on, tr_off, r["c"], r["lines"])
        obs_all.append(obs)
        for cb in COMBOS:
            per[cb].append(mismatch(obs, table[i][cb]))
    for i, (r, obs) in enumerate(zip(rows, obs_all)):
        best = min(COMBOS, key=lambda cb: per[cb][i])
        log(f"      {r['c']:.2f}s {show(obs)}; best {best} {per[best][i]:.2f}")
    return per, obs_all


def decay_decide(per, rows, log):
    """線の当てはめが合った窓（誤差 modfit.FIT_MAX 以内）の差の最大で通りを並べ、持続の音の AM・VIB と同じ形で決める（最良が BEST_MAX 以内なら、
    最良から 1 以内の通りを残す）。最大を取るのは、モジュレータが見えない窓のように区別のつかない窓が、どの通りにも同じ差を与えて
    決め手を薄めないため"""
    names = ["C.AM", "C.VIB", "M.AM", "M.VIB"]
    good = [i for i, r in enumerate(rows) if r["err"] <= mf.FIT_MAX]
    if not good:
        log("    no window fits")
        return [], {n: [] for n in names}, {}
    agg = {cb: max(per[cb][i] for i in good) for cb in COMBOS}
    scores = sorted((agg[cb], cb) for cb in COMBOS)
    ok = [cb for s, cb in scores if s <= scores[0][0] + 1.0] if scores[0][0] <= BEST_MAX else []
    sets = {n: sorted({c[i] for c in ok}) for i, n in enumerate(names)}
    log(f"    {len(good)} of {len(rows)} windows fit; by max: " + "; ".join(f"{cb} {s:.2f}" for s, cb in scores[:6]))
    log(f"    within tolerance {ok}; " + " ".join(f"{n} {sets[n]}" for n in names))
    return ok, sets, agg


def decay_truth(seed, k):
    """確かめに使う、減衰する乱数のユーザー音色。キャリアとモジュレータの DR・SL・EGT・RR は乱数、AM・VIB も乱数、TL は 8〜40"""
    rng = random.Random(f"lfodecay-{seed}-{k}")
    v = dict(mf.HOLD_BASE, **{"C.ML": rng.choice(mf.MULTS), "M.ML": rng.choice(mf.MULTS), "M.FB": rng.randrange(8),
                              "M.DM": rng.randrange(2), "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 41),
                              "C.AM": rng.randrange(2), "C.PM": rng.randrange(2), "M.AM": rng.randrange(2), "M.PM": rng.randrange(2)})
    v.update({"C.DR": rng.randint(1, 5), "C.SL": rng.randrange(16), "C.EG": rng.randrange(2), "C.RR": rng.randint(1, 6),
              "M.DR": rng.randint(1, 10), "M.SL": rng.randrange(16), "M.EG": rng.randrange(2), "M.RR": rng.randint(1, 8)})
    return v


def decay_run(x, rate, nominal, items, engine, log):
    """items は音ごとの (名前, 格子を描く組の集合 (pairs, fbs, dms, dcs), 正解の通りか None)。pair_song の録音 x を当てる"""
    x = x - np.median(x)
    floor = floor_db(x, rate)
    notes = mf.hw_notes_at(x, rate, nominal)
    out = []
    for j, (name, (pair, fbs, dms, dcs), truth) in enumerate(items):
        on, off = notes[2 * j], notes[2 * j + 1]
        log(f"{name}: MULT {pair} FB {fbs} DM {dms} DC {dcs}" + (f"; truth (C.AM, C.VIB, M.AM, M.VIB) = {truth}" if truth else ""))
        if on is None or off is None:
            log("    note not found")
            continue
        hold = min(on[1] - on[0], off[1] - off[0], PAIR_HOLD)
        grid = decay_grid(engine, pair, fbs, dms, dcs)
        rows = decay_plan(x, rate, off[0], grid, floor, hold, log)
        if not rows:
            log("    no window above the floor")
            continue
        table = model_table(engine, rows, dict(mf.HOLD_BASE))
        per, obs = decay_fit(x, rate, on[0], off[0], rows, table, log)
        ok, sets, agg = decay_decide(per, rows, log)
        if truth and agg:
            wrong = [n for i, n in enumerate(["C.AM", "C.VIB", "M.AM", "M.VIB"]) if len(sets[n]) == 1 and sets[n][0] != truth[i]]
            log(f"    truth {agg[truth]:.2f} {'inside' if truth in ok else 'OUTSIDE'}; decided bits wrong: {wrong}")
        out.append({"name": name, "truth": truth, "rows": rows, "observed": obs, "ok": ok, "sets": sets,
                    "per": {str(cb): v for cb, v in per.items()}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="AM・VIB を LFO が動いたまま録った音の揺れから当てる")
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
    rm = sub.add_parser("rom", help="内蔵音色を lfo_song の形で録り、AM・VIB を当てる")
    rm.add_argument("--rom-json", required=True)
    rm.add_argument("--engine", required=True)
    rm.add_argument("--port", required=True)
    rm.add_argument("--device", required=True)
    rm.add_argument("--out", required=True)
    rm.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    rm.add_argument("--json")
    for name in ("dtruth", "hwdtruth"):
        s = sub.add_parser(name, help="減衰する乱数の正解を、動かした音と止めた音の組で鳴らして当てる")
        s.add_argument("--seed", required=True)
        s.add_argument("--truths", required=True)
        s.add_argument("--engine", required=True)
        s.add_argument("--json")
        if name == "hwdtruth":
            s.add_argument("--port", required=True)
            s.add_argument("--device", required=True)
            s.add_argument("--out", required=True)
    rd = sub.add_parser("romdecay", help="減衰する内蔵音色を、動かした音と止めた音の組で録り、窓ごとに当てる")
    rd.add_argument("--rom-json", required=True)
    rd.add_argument("--engine", required=True)
    rd.add_argument("--port", required=True)
    rd.add_argument("--device", required=True)
    rd.add_argument("--out", required=True)
    rd.add_argument("--patches", default="2,3,4,11,13,14,15")
    rd.add_argument("--json")
    args = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    out = []
    if args.cmd in ("dtruth", "hwdtruth"):
        ks = [int(v) for v in args.truths.split(",")]
        truths = [decay_truth(args.seed, k) for k in ks]
        song, nominal = pair_song(truths)
        if args.cmd == "hwdtruth":
            wav = Path(args.out)
            mf.record_if_needed(song, wav, args.port, args.device)
            rate, x = hwcheck.read_wav(str(wav))
        else:
            rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
            x = np.array(left, dtype=float)
        items = []
        for k, v in zip(ks, truths):
            items.append((f"truth {k} (C DR {v['C.DR']} SL {v['C.SL']} EGT {v['C.EG']} RR {v['C.RR']}; M DR {v['M.DR']} SL {v['M.SL']} "
                          f"EGT {v['M.EG']} RR {v['M.RR']} TL {v['M.TL']})",
                          ((v["C.ML"], v["M.ML"]), [v["M.FB"]], [v["M.DM"]], [v["C.DC"]]),
                          (v["C.AM"], v["C.PM"], v["M.AM"], v["M.PM"])))
        out = decay_run(x, rate, nominal, items, args.engine, log)
    elif args.cmd == "romdecay":
        ks = [int(v) for v in args.patches.split(",")]
        song, nominal = pair_song(ks)
        wav = Path(args.out)
        mf.record_if_needed(song, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
        rom_json = args.rom_json.split(",")
        items = []
        for k in ks:
            d = mf.decided_sets(rom_json, k)
            if d is None or d[0] is None:
                # モジュレータの組が決まらない音色は、モジュレータを TL 63 の格子に限ってキャリアの AM・VIB だけを読む
                entries = [e for path in rom_json for e in json.loads(Path(path).read_text(encoding="utf-8")) if e["patch"] == k]
                cm = {cb[0] for e in entries for w in e["windows"] if w["fit"] for cb, _ in w["top"][:1]}
                if len(cm) != 1:
                    log(f"patch {k}: the carrier MULT is not decided; skipped")
                    continue
                items.append((f"patch {k} (modulator not decided; carrier only)", ((next(iter(cm)), 1), [0], [0], [0, 1]), None))
            else:
                items.append((f"patch {k}", d, None))
        out = decay_run(x, rate, nominal, items, args.engine, log)
    elif args.cmd in ("truth", "hwtruth"):
        ks = [int(v) for v in args.truths.split(",")]
        truths = [lfo_truth(args.seed, k) for k in ks]
        song, nominal = lfo_song(truths)
        if args.cmd == "hwtruth":
            wav = Path(args.out)
            mf.record_if_needed(song, wav, args.port, args.device)
            rate, x = hwcheck.read_wav(str(wav))
        else:
            rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
            x = np.array(left, dtype=float)
        x = x - np.median(x)
        notes = mf.hw_notes_at(x, rate, nominal)
        for k, v, note in zip(ks, truths, notes):
            truth = (v["C.AM"], v["C.PM"], v["M.AM"], v["M.PM"])
            log(f"truth {k}: MULT {(v['C.ML'], v['M.ML'])} FB {v['M.FB']} DM {v['M.DM']} DC {v['C.DC']} TL {v['M.TL']}; (C.AM, C.VIB, M.AM, M.VIB) = {truth}")
            if note is None:
                log("    note not found")
                continue
            lines = strong_lines(x, rate, note[0])
            obs = features(x, rate, note[0], lines)
            log(f"    lines {[round(f) for f in lines]}; observed {show(obs)}")
            base = dict(v, **{"C.AM": 0, "C.PM": 0, "M.AM": 0, "M.PM": 0})
            table = combo_features(args.engine, base, lines)
            ok, sets = decide(obs, table, log)
            log(f"    truth {'inside' if truth in ok else 'OUTSIDE'}; decided bits wrong: "
                + str([n for i, n in enumerate(['C.AM', 'C.VIB', 'M.AM', 'M.VIB']) if len(sets[n]) == 1 and sets[n][0] != truth[i]]))
            out.append({"key": k, "truth": truth, "observed": obs, "ok": ok})
    else:
        ks = [int(v) for v in args.patches.split(",")]
        song, nominal = lfo_song(ks)
        wav = Path(args.out)
        mf.record_if_needed(song, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
        x = x - np.median(x)
        notes = mf.hw_notes_at(x, rate, nominal)
        rom_json = args.rom_json.split(",")
        for k, note in zip(ks, notes):
            entries = [e for path in rom_json for e in json.loads(Path(path).read_text(encoding="utf-8")) if e["patch"] == k]
            d = mf.decided_sets(rom_json, k)
            # 実効の TL は、b1 の録音の 1.5 秒の窓（無ければ最後の合った窓）の最良の値
            fits = [w for e in entries for w in e["windows"] if w["fit"]]
            eff = fits[min(2, len(fits) - 1)]["best"][5] if fits else None
            if d is None or d[0] is None:
                # モジュレータの組が決まらない音色は、モジュレータを TL 63 にしてキャリアの AM・VIB だけを読む
                cmults = {cb[0] for w in fits for cb, e in w["top"][:1]}
                if len(cmults) != 1:
                    log(f"patch {k}: the carrier MULT is not decided; skipped")
                    continue
                pair, fbs, dms, dcs, eff = (next(iter(cmults)), 1), [0], [0], [fits[0]["best"][4]], 63
                log(f"patch {k}: modulator not decided; carrier only (modulator TL 63)")
            else:
                pair, fbs, dms, dcs = d
            if note is None:
                log(f"patch {k}: note not found")
                continue
            lines = strong_lines(x, rate, note[0])
            obs = features(x, rate, note[0], lines)
            log(f"patch {k}: MULT {pair} FB {fbs[0]} DM {dms[0]} DC {dcs[0]} effective TL {eff}; lines {[round(f) for f in lines]}")
            log(f"    observed {show(obs)}")
            base = dict(mf.HOLD_BASE, **{"C.ML": pair[0], "M.ML": pair[1], "M.FB": fbs[0], "M.DM": dms[0], "C.DC": dcs[0],
                                         "M.TL": eff if eff is not None else 30, "C.AM": 0, "C.PM": 0, "M.AM": 0, "M.PM": 0})
            table = combo_features(args.engine, base, lines)
            ok, sets = decide(obs, table, log)
            out.append({"key": k, "observed": obs, "ok": ok, "sets": sets})
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
