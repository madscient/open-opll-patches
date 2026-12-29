"""内蔵音色のキャリアの AR（と KSR）を、キーオンからの立ち上がりの形で当てる。ブロック 4 の速さの値が FAST_RATE4 以上（KSR 0 なら AR 11 以上）の
候補ばかりなら、1 つに決めず「速い」と返す。候補がその 1 段手前まで来ていれば、決めずに「これ以上」（least）と返す。

    py estimate/arfit.py truth --seed S --truths 1,...,8 --engine DLL                          # 模型の乱数の正解で確かめる
    py estimate/arfit.py hwtruth --seed S --truths 1,...,8 --engine DLL --port COMn --device N --out REC.wav
    py estimate/arfit.py rom --engine DLL --port COMn --device N --out REC.wav [--patches 1,...,15] [--rom-json A.json,B.json]

メロディのチャンネルで DAC に出るのはキャリアだけなので、立ち上がりの大きさの形は主にキャリアのエンベロープで決まる。ただし変調の
深い音（模型で TL 7・FB 6）は、1 周期の窓の大きさがアタックの後に 2〜3dB 下がって波打つので、モジュレータにもよる。
大きさは、線の間隔の 1 周期の窓の滑る実効値（1 標本ずつ）で、音の最大に対する dB。START を越えた時刻を起点に、LEVELS の各 dB に
着くまでの時間を測り、キャリアだけのユーザー音色（同じ MULT・DC、AR 0〜15、KSR 0・1）を模型で同じ形に描いた時間と比べる。
ブロック 4 と 7 で鳴らす。ブロック 7 は 1 周期の窓が 0.28ms で速い AR を分け、2 つのブロックの速さの差で KSR を分ける（KSR が速さに
足す値は、KSR 0 ならブロックの半分、KSR 1 ならブロックの 2 倍と F-Num の最上位）。
EG のタイマーの位相で立ち上がりの刻みの時刻がずれるので、模型はキーオンの時刻を PHASES 通りにずらして描き、最も近いものを取る。
LFO は TEST の b1 で止め、離すときは解放を速くして、次のキーオンが無音から始まるようにする（解放の途中のキーオンは、速さ 12 で一度
沈めてからアタックに入る）。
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
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

R = vgm.VGM_RATE
FS_CHIP = 3579545 / 72
BLOCKS = (4, 7)
REPEAT = 3
HOLD, GAP = 0.4, 0.3
LGRID = np.arange(-36.0, 0.0 + 1e-9, 0.25)              # 時刻を測る dB の格子（物差しの 0dB に対する）
USE = (-30.0, -6.0)                                     # 比べる dB の範囲（アタックの下半分）
OFFSETS = np.arange(-3.0, 3.0 + 1e-9, 0.25)              # 物差しの 0dB の取り違えを吸収する、上下のずらし
REF_SPAN = 8                                            # 物差しの 0dB を取る区間（窓の何個分）
NOISE_MARGIN = 6.0
MIN_SNR = 20.0
# 比べる段がこれに満たない音は決め方に使わない（USE の範囲は 97 段）。雑音の床が高い録音のブロック 7 の音は使える段が 38〜49 しか無く、
# 上の 12dB ほどだけで比べた音が、内蔵音色 1・8 の答えを崩した。確かめの組では 0〜64 のどれでも結果が同じで、値はそこからは
# 決まらない
MIN_USABLE = 48
FAST_RATE4 = 46                                         # この速さの値（ブロック 4）から上は AR を決めない（summarize）
NOISE_SPAN = (0.15, 0.05)                               # 雑音を測る区間（キーオンの何秒前から何秒前まで）。前の音は GAP の頭で消えている
PHASES = [round(i * 97.3) for i in range(16)]            # 模型のキーオンの時刻のずらし（VGM の標本。0〜33ms）
# 許す差 = TOL_ABS + TOL_REL × 模型の立ち上がりの長さ。実チップの乱数の正解 h1・h2（20 個）で振り、外れが 0 で決まったものと「速い」が
# 最も多い組を選んだ
TOL_ABS, TOL_REL = 0.05e-3, 0.15
ARS = range(16)
CARRIER_MULTS, MOD_MULTS = [0, 1, 2], [0, 1, 2, 3]
DAMP = op.encode(dict(mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63}))
# 推定した表の内蔵音色のキャリアの MULT・DC と、線の間隔（キャリアとモジュレータの倍率の最大公約数。モジュレータが決まらない 2・12 は
# キャリアの倍率）
ROM = {1: (1, 1, 1), 2: (1, 0, 1), 3: (1, 0, 1), 4: (1, 0, 1), 5: (1, 0, 1), 6: (2, 0, 1), 7: (1, 0, 1), 8: (1, 1, 1),
       9: (1, 0, 1), 10: (1, 1, 1), 11: (1, 1, 1), 12: (1, 0, 1), 13: (0, 0, 0.5), 14: (1, 0, 1), 15: (1, 0, 1)}


def rom_entry(rom_json, k):
    """modfit rom の JSON（複数の録音）から、音色 k の (キャリアの MULT, DC, 線の間隔)。モジュレータの組が決まらない音色は、最良の窓の
    キャリアの MULT と、線の間隔をキャリアの倍率にする（ROM の 2・12 と同じ扱い）。決まらなければ None"""
    d = mf.decided_sets(rom_json, k)
    if d is not None and d[0] is not None and len(d[3]) == 1:
        (cm, mm), dc = d[0], d[3][0]
        return cm, dc, spacing(cm, mm)
    entries = [e for path in rom_json for e in json.loads(Path(path).read_text(encoding="utf-8")) if e["patch"] == k]
    cms = {cb[0] for e in entries for w in e["windows"] if w["fit"] for cb, _ in w["top"][:1]}
    dcs = {cb[4] for e in entries for w in e["windows"] if w["fit"] for cb, _ in w["top"][:1]}
    if len(cms) != 1 or len(dcs) != 1:
        return None
    cm = next(iter(cms))
    return cm, next(iter(dcs)), mf.RATIO[cm]


def f_base(block):
    """ブロック block・F-Num 290 の MULT 1 の周波数"""
    return mf.FNUM * FS_CHIP * 2 ** (block - 1) / 2 ** 18


def spacing(cm, mm):
    """キャリアとモジュレータの MULT のレジスタ値から、線の間隔（MULT 1 の周波数に対する倍率）"""
    a, b = round(2 * mf.RATIO[cm]), round(2 * mf.RATIO[mm])
    return math.gcd(a, b) / 2


def ar_song(voices, hold=HOLD, gap=GAP, repeat=REPEAT, offsets=None, holds=None, blocks=BLOCKS):
    """voices（dict はユーザー音色、int は内蔵音色の番号）を、blocks のブロックごとに repeat 回鳴らす。返すのは曲と、音ごとの (予定の頭, ブロック)。
    offsets を与えると、音ごとにキーオンをその VGM の標本だけ遅らせる（模型で EG のタイマーの位相を変える）。holds は音色ごとの押す秒"""
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF), (0, 0x30, 0x00)]
    ev += [(0, i, val) for i, val in enumerate(DAMP)]
    t = mf.HW_LEAD
    nominal = []
    j = 0
    for vi, v in enumerate(voices):
        h = holds[vi] if holds else hold
        for block in blocks:
            key = (block << 1) | (mf.FNUM >> 8)
            for _ in range(repeat):
                pre = round((t - min(0.1, gap / 2)) * R)
                on = round(t * R) + (offsets[j] if offsets else 0)
                off = on + round(h * R)
                ev.append((pre, 0x20, key))
                if isinstance(v, dict):
                    ev += [(pre, i, val) for i, val in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
                    fast = op.encode(dict(v, **{"M.RR": 15, "C.RR": 15}))
                    ev += [(off, 6, fast[6]), (off, 7, fast[7])]
                else:
                    ev += [(pre, 0x30, v << 4), (off, 0x30, 0x00)]
                ev += [(on, 0x20, 0x10 | key), (off, 0x20, key)]
                nominal.append((on / R, block))
                t += h + gap + (offsets[j] / R if offsets else 0)
                j += 1
    ev.append((round(t * R), 0x0F, 0x00))
    return mf.write_events(ev, t), nominal


def win_level(seg, n):
    """n 標本の窓の滑る、窓の中の平均を引いた分散（dB）"""
    c1 = np.concatenate([[0], np.cumsum(seg)])
    c2 = np.concatenate([[0], np.cumsum(seg ** 2)])
    mean = (c1[n:] - c1[:-n]) / n
    return 10 * np.log10(np.maximum((c2[n:] - c2[:-n]) / n - mean ** 2, 0) + 1e-20)


def rise(x, rate, t0, block, space, hold=HOLD, noise=True):
    """t0（秒）の 20ms 前から hold 秒の、線の間隔の 1 周期の窓の滑る実効値が、LGRID の各 dB に初めて着く時刻（秒。起点は窓の頭）。
    着かない段は inf。比べるときは、ずらしを揃えてから差を見る（note_dist）。−24dB を越えた時刻を起点にすると、アタックの段の跳びの
    どこで越えるかで起点が動き、同じ音の 3 回で時間が 0.1ms と 1.4ms に割れた（模型の乱数の正解）。
    物差しの 0dB は、最大の 3dB 下に初めて着いてから REF_SPAN 窓の中央値。変調の深い音は、アタックの後に大きさが 2〜3dB 下がって
    波打ち、最大がその後のとがりに出て、最大を 0dB にすると上の段の時刻が大きくずれた（模型の乱数の正解）"""
    n = max(2, int(round(rate / (f_base(block) * space))))
    a = max(0, int((t0 - 0.02) * rate))
    b = min(len(x) - n, int((t0 + hold) * rate))
    if b - a < n * 4:
        return None
    # 窓の中の平均を引いた分散で測る。DC 1 の音色は信号そのものが直流分を持ち、模型の出力には残るが、録音では台の交流結合が削る
    # （**推測**: 結合の時定数は測っていない）。窓ごとに平均を引けば、どちらの側でも直流が消える
    lv = win_level(x[a:b + n], n)
    i3 = int(np.flatnonzero(lv >= lv.max() - 3)[0])
    # 物差しの 0dB を取る区間が、離す前（窓の終わり）に収まらない音は、アタックが終わっていないので使わない
    if i3 + REF_SPAN * n > len(lv) - n:
        return None
    ref = float(np.median(lv[i3:i3 + REF_SPAN * n]))
    lv -= ref
    # 録音では音の手前の雑音が物差しの 0dB の −30〜−45dB に出て（DC 1 の音色は出力が小さく床が近い）、初めて着く時刻を雑音のとがりで
    # 拾い、同じ音で 0.3ms と 11〜20ms に割れた。立ち上がりの起点を、−20dB に着く前に雑音の上 95% から 3dB 上を最後に割った時刻にして、
    # そこから後で初めて着く時刻を測る（i3 の手前で最後に下から越えた時刻にすると、段の板の上の雑音で段の終わりに寄った）。
    # 雑音から NOISE_MARGIN dB 以内の段は NaN にして比べない。雑音は、前の音が消えた後の NOISE_SPAN の区間で測る（−20dB の手前で
    # 測ると、遅いアタックの最初の段の板を雑音に数えた）。模型は雑音が無いので noise=False で測らない
    if noise:
        pa, pb = int((t0 - NOISE_SPAN[0]) * rate), int((t0 - NOISE_SPAN[1]) * rate)
        pre = win_level(x[max(0, pa):pb], n) - ref if pb - pa > 4 * n and pa >= 0 else np.array([])
        noise_db = float(np.percentile(pre, 95)) if len(pre) else -math.inf
        # 頭を予定の時刻で取るので、ほとんど鳴っていない音でも値が出る。物差しの 0dB が雑音から MIN_SNR 上に無い音は使わない
        if noise_db > -MIN_SNR:
            return None
    else:
        noise_db = -math.inf
    i20 = int(np.flatnonzero(lv >= -20)[0])
    noise = noise_db
    low = np.flatnonzero(lv[:i20] < noise + 3)
    i_start = int(low[-1]) if len(low) else 0
    first = np.maximum.accumulate(lv[i_start:])
    out = []
    for L in LGRID:
        if L <= noise + NOISE_MARGIN:
            out.append(math.nan)
            continue
        i = int(np.searchsorted(first, L))
        out.append((i_start + i) / rate if i < len(first) else math.inf)
    return out


def carrier_voice(cm, dc, ksr, ar):
    return dict(mf.HOLD_BASE, **{"C.ML": cm, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": dc, "M.TL": 63, "M.AR": 0,
                                 "C.KR": ksr, "C.AR": ar})


def cand_table(engine, cm, dc, space, ksrs=(0, 1), blocks=BLOCKS):
    """キャリアだけのユーザー音色の (AR, KSR) ごとに、ブロックごとの立ち上がりの時間を PHASES 通り。{(ar, ksr): {block: [時間の並び]}}"""
    keys = [(ar, ksr) for ksr in ksrs for ar in ARS]
    voices, offsets, holds = [], [], []
    # 模型の音は、アタックが終わって物差しの 0dB を取れる長さだけ描く（AR 1 段で長さは約 2 倍。AR 4 は 0.15 秒）。0dB を取る
    # 区間（REF_SPAN 窓）のぶんを、ブロック 4 より低いときだけ足す（ブロック 2 は窓が 9ms、REF_SPAN 窓で 73ms）。ブロック 4・7 の表は、
    # 音の長さを変えると曲の中のキーオンの位相が変わるので、許す差を合わせたときの長さのままにする
    ref = REF_SPAN / (f_base(min(blocks)) * space) + 0.01 if min(blocks) < 4 else 0.0
    for ar, ksr in keys:
        for ph in PHASES:
            voices.append(carrier_voice(cm, dc, ksr, ar))
            offsets += [ph] * (len(blocks))
            holds.append(HOLD if ar <= 4 else (0.15 if ar <= 6 else 0.06) + ref)
    # 模型は離すとすぐ消える（RR 15）ので、音の間隔を詰める
    song, nominal = ar_song(voices, repeat=1, offsets=offsets, holds=holds, gap=0.04, blocks=blocks)
    rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
    x = np.array(left, dtype=float)
    table = {k: {b: [] for b in blocks} for k in keys}
    j = 0
    for vi, k in enumerate(keys):
        for pi in range(len(PHASES)):
            for b in blocks:
                t0, blk = nominal[j]
                assert blk == b
                table[k][b].append(rise(x, rate, t0, b, space, holds[vi * len(PHASES) + pi], noise=False))
                j += 1
    return table


_SEL = (LGRID >= USE[0] - 1e-9) & (LGRID <= USE[1] + 1e-9)


def note_dist(obs, model):
    """1 つの音の USE の範囲の各 dB に着く時刻と、模型の 1 つの位相の時刻（OFFSETS の上下のずらしを付けた dB で読む）の差を、
    最もよく合う時間のずらしで揃えた後の差の幅の半分（許す差で割る）。上下のずらしは最もよく合うものを取る。許す差の相対の分は、
    模型の USE の範囲の立ち上がりの長さに掛ける"""
    o_all = np.array(obs)[_SEL]
    use = ~np.isnan(o_all)
    if use.sum() < 4:
        return math.inf
    o = o_all[use]
    if not np.isfinite(o).all():
        return math.inf
    m_all = np.array(model)
    idx0 = np.flatnonzero(_SEL)[use]
    best = math.inf
    for off in OFFSETS:
        k = int(round(off / 0.25))
        idx = idx0 + k
        if idx[0] < 0 or idx[-1] >= len(m_all):
            continue
        m = m_all[idx]
        if not np.isfinite(m).all():
            continue
        d = o - m
        best = min(best, (d.max() - d.min()) / 2 / (TOL_ABS + TOL_REL * (m[-1] - m[0])))
    return best


def usable(obs):
    """USE の範囲で比べられる段の数"""
    return int(np.sum(~np.isnan(np.array(obs)[_SEL])))


def decide(notes_by_block, table, log):
    """候補 (AR, KSR) ごとに、音ごとに模型の位相の最も近いものとの差を取り、全部の音の最大。1 以内の候補を残す。
    比べる段（USE の範囲で雑音の条件に外れない段）が MIN_USABLE に満たない音は使わない"""
    notes_by_block = {b: [o if o is not None and usable(o) >= MIN_USABLE else None for o in v] for b, v in notes_by_block.items()}
    if not any(o is not None for v in notes_by_block.values() for o in v):
        log("    no usable note")
        return [], {k: math.inf for k in table}
    scores = {}
    for k, by_block in table.items():
        worst = 0.0
        for b, obs_list in notes_by_block.items():
            models = [m for m in by_block[b] if m is not None]
            for obs in obs_list:
                if obs is None:
                    continue
                worst = max(worst, min((note_dist(obs, m) for m in models), default=math.inf))
        scores[k] = worst
    ranked = sorted(scores, key=scores.get)
    ok = [k for k in ranked if scores[k] <= 1.0]
    log("    best: " + "; ".join(f"AR {k[0]} KSR {k[1]} {scores[k]:.2f}" for k in ranked[:6]))
    log(f"    within tolerance: AR {sorted({k[0] for k in ok})} KSR {sorted({k[1] for k in ok})} pairs {ok}")
    return ok, scores


def rate4(ar, ksr):
    """ブロック 4・F-Num 290 のアタックの速さの値（4 × AR ＋ KSR の足し分。KSR 0 は 2、KSR 1 は 9）"""
    return min(63, 4 * ar + (9 if ksr else 2))


def summarize(ok):
    """集合から返す答え。集合の全部の速さの値が FAST_RATE4 以上なら「速い」として AR を決めない（模型・実チップの乱数の正解で、
    速い側は集合が AR 10〜15 に広がり、1 つに決めた 1 個が外れた。1 周期 0.28ms の窓では、AR 12〜15 の 0.1〜0.3ms の違いが埋もれる）。
    候補の速い端が FAST_RATE4 の 1 段（AR 1 つ、速さの値で 4）手前まで来ていれば「これ以上」とし、遅い端だけを答えにする。境の上の候補は互いに
    見分けられないので、境のすぐ下の候補だけが残っても、もっと速い音の見間違いのことがある（VRC7 の 3 は AR 11・KSR 1 で、AR 9・KSR 1 だけが残った）。
    どちらでもなく、AR が 1 つなら「決まった」、2 つ以上なら集合をそのまま返す"""
    if not ok:
        return {"kind": "none"}
    rates = [rate4(*k) for k in ok]
    if min(rates) >= FAST_RATE4:
        return {"kind": "fast", "min_rate4": min(rates)}
    ars = sorted({k[0] for k in ok})
    kind = "least" if max(rates) + 4 >= FAST_RATE4 else "decided" if len(ars) == 1 else "set"
    return {"kind": kind, "ar": ars, "ksr": sorted({k[1] for k in ok}), "rate4": [min(rates), max(rates)], "pairs": ok}


def show(obs):
    """−30・−24・−18・−12・−6・−3・−1dB に着く時刻の、−30dB からの差（ms）"""
    if not obs:
        return "None"
    pick = [obs[int(round((L - LGRID[0]) / 0.25))] for L in (-30, -24, -18, -12, -6, -3, -1)]
    base = next((v for v in pick if not math.isnan(v)), 0.0)
    return "[" + " ".join("-" if math.isnan(v) else "inf" if math.isinf(v) else f"{(v - base) * 1000:.2f}" for v in pick) + "] ms"


def ar_truth(seed, k, ar_range=(4, 15)):
    """確かめに使う乱数のユーザー音色。キャリアの AR（ar_range の内）・KSR・MULT・DC と、モジュレータの値（AR を含む）は乱数。
    キャリアは AR の後に DR 0〜5 で減衰する"""
    rng = random.Random(f"arfit-{seed}-{k}")
    v = {name: 0 for name in op.FIELDS}
    # MULT は内蔵音色の範囲（キャリア ½〜2、モジュレータ 1〜3）。ブロック 7 で 25kHz を越えて折り返る線が多いと、線の間隔の窓の
    # 実効値が波打つ（キャリアの MULT 8 の正解で外れた決定が出た）
    v.update({"C.ML": rng.choice(CARRIER_MULTS), "M.ML": rng.choice(MOD_MULTS), "M.FB": rng.randrange(8), "M.DM": rng.randrange(2),
              "C.DC": rng.randrange(2), "M.TL": rng.randrange(0, 41), "M.KR": rng.randrange(2), "C.KR": rng.randrange(2),
              "C.AR": rng.randint(*ar_range), "C.DR": rng.randint(0, 5), "C.SL": rng.randrange(16), "C.EG": 1, "C.RR": 15,
              "M.AR": rng.randint(4, 15), "M.DR": rng.randint(0, 8), "M.SL": rng.randrange(16), "M.EG": 1, "M.RR": 15})
    return v


def fit_notes(x, rate, nominal, items, engine, log, blocks=BLOCKS):
    """items は曲の音色の順の (名前, (キャリアの MULT, DC, 線の間隔) か None, KSR の候補, 正解の (AR, KSR) か None)。None の音色は飛ばす"""
    x = x - np.median(x)
    # 頭は、曲の予定の時刻に録音全体のずれ（見つけた頭と予定の差の中央値）を足した時刻。音ごとに見つけた頭を使うと、遅いアタックや
    # 小さい音で床から 20dB を越えるのが遅れて区間が短く切れるか、見つからずに次の音を拾った（実チップの乱数の正解。遅い音を「速い」と
    # 外した）。h2 の録音では、見つかった 67 音のうち 47 音が中央値から ±8ms の内で、残りの 20 音は遅れて見つかった（早いものは無い）
    found = mf.hw_notes_at(x, rate, [t for t, _ in nominal])
    shifts = [f[0] - t for f, (t, _) in zip(found, nominal) if f is not None]
    shift = float(np.median(shifts)) if shifts else 0.0
    log(f"recording shift {shift:.3f} s (median of {len(shifts)} found onsets)")
    per_voice = len(blocks) * REPEAT
    if len(nominal) != len(items) * per_voice:
        raise SystemExit(f"{len(items)} items do not match the song ({len(nominal)} notes, {per_voice} per voice)")
    tables = {}
    out = []
    for j, (name, params, ksrs, truth) in enumerate(items):
        if params is None:
            log(f"{name}: the carrier MULT or DC is not decided; skipped")
            continue
        cm, dc, space = params
        log(f"{name}: carrier MULT {cm} DC {dc} line spacing {space}" + (f"; truth (AR, KSR) = {truth}" if truth else ""))
        notes_by_block = {b: [] for b in blocks}
        for i in range(per_voice):
            t, b = nominal[j * per_voice + i]
            obs = rise(x, rate, t + shift, b, space, HOLD)
            notes_by_block[b].append(obs)
            log(f"    block {b}: {show(obs)}")
        key = (cm, dc, space, tuple(ksrs))
        if key not in tables:
            tables[key] = cand_table(engine, cm, dc, space, ksrs, blocks)
        ok, scores = decide(notes_by_block, tables[key], log)
        res = summarize(ok)
        log(f"    result: {res}")
        if truth:
            t = tuple(truth)
            if res["kind"] == "fast":
                verdict = "fast, truth rate4 " + ("ok" if rate4(*t) >= res["min_rate4"] else "WRONG (below the bound)")
            elif res["kind"] == "least":
                verdict = f"rate4 {res['rate4'][0]} or faster, truth " + ("ok" if rate4(*t) >= res["rate4"][0] else "WRONG (below the bound)")
            elif res["kind"] == "decided":
                verdict = "AR decided " + ("ok" if res["ar"] == [t[0]] else "WRONG")
            elif res["kind"] == "set":
                verdict = "AR set " + ("contains truth" if t in ok else "MISSES truth")
            else:
                verdict = "nothing decided"
            log(f"    truth {t} score {scores[t]:.2f}: {verdict}")
        out.append({"name": name, "truth": truth, "notes": {str(b): v for b, v in notes_by_block.items()}, "ok": ok,
                    "result": res, "scores": {f"{k[0]},{k[1]}": v for k, v in scores.items()}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="キャリアの AR と KSR を立ち上がりの形で当てる")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("truth", "hwtruth"):
        s = sub.add_parser(name)
        s.add_argument("--seed", required=True)
        s.add_argument("--truths", required=True)
        s.add_argument("--ar-range", default="4,15", help="正解のキャリアの AR の範囲（両端を含む）")
        s.add_argument("--engine", required=True)
        s.add_argument("--json")
        if name == "hwtruth":
            s.add_argument("--port", required=True)
            s.add_argument("--device", required=True)
            s.add_argument("--out", required=True)
    rm = sub.add_parser("rom")
    rm.add_argument("--engine", required=True)
    rm.add_argument("--port", required=True)
    rm.add_argument("--device", required=True)
    rm.add_argument("--out", required=True)
    rm.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    rm.add_argument("--json")
    rm.add_argument("--rom-json", help="modfit rom の JSON（カンマで並べる）。省くと ROM に書いた YM2413B の値を使う")
    for s in (sub.choices["truth"], sub.choices["hwtruth"], rm):
        s.add_argument("--blocks", default=",".join(str(b) for b in BLOCKS), help="鳴らすブロック（KSR を分けるのにブロック 2 を足す）")
    args = ap.parse_args(argv)
    if args.cmd == "rom" and not args.rom_json and ":" in args.port and not args.port.upper().startswith("MSXGCA:"):
        ap.error("--port names a chip; give --rom-json (ROM holds the YM2413B values)")
    blocks = tuple(int(v) for v in args.blocks.split(","))

    def log(s):
        print(s, flush=True)

    if args.cmd in ("truth", "hwtruth"):
        ks = [int(v) for v in args.truths.split(",")]
        ar_range = tuple(int(v) for v in args.ar_range.split(","))
        truths = [ar_truth(args.seed, k, ar_range) for k in ks]
        song, nominal = ar_song(truths, blocks=blocks)
        if args.cmd == "hwtruth":
            wav = Path(args.out)
            mf.record_if_needed(song, wav, args.port, args.device)
            rate, x = hwcheck.read_wav(str(wav))
            x = np.asarray(x, dtype=float)
        else:
            rate, left, _ = vgm2wav.render(vgm.read(song.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
            x = np.array(left, dtype=float)
        items = [(f"truth {k} (M.AR {v['M.AR']} M.TL {v['M.TL']} M.MULT {v['M.ML']} FB {v['M.FB']})",
                  (v["C.ML"], v["C.DC"], spacing(v["C.ML"], v["M.ML"])), (0, 1), (v["C.AR"], v["C.KR"])) for k, v in zip(ks, truths)]
        out = fit_notes(x, rate, nominal, items, args.engine, log, blocks)
    else:
        ks = [int(v) for v in args.patches.split(",")]
        song, nominal = ar_song(ks, blocks=blocks)
        wav = Path(args.out)
        mf.record_if_needed(song, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
        x = np.asarray(x, dtype=float)
        if args.rom_json:
            rom_json = args.rom_json.split(",")
            items = []
            for k in ks:
                # 値の決まらない音色も並びに残す（fit_notes は並びの順で曲の音と組にするので、抜くと後ろの音色が前の音色の音を当てる）
                items.append((f"patch {k}", rom_entry(rom_json, k), (0, 1), None))
        else:
            items = [(f"patch {k}", ROM[k], (0, 1), None) for k in ks]
        out = fit_notes(x, rate, nominal, items, args.engine, log, blocks)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
