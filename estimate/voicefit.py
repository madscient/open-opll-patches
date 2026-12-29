"""推定した値のユーザー音色と内蔵音色を、同じチップの同じ曲で鳴らし、波形を直接比べて残りの値を選ぶ。

    py estimate/voicefit.py sweep --values V.json --patch K --sweep FIELD=RANGE [--sweep ...] [--set FIELD=V,...] --port P --device N --out REC.wav
        [--truth] [--blocks 4] [--repeat 3] [--rom-repeat 8] [--json OUT]

values は {番号: {欄: 値 | 候補の並び | null}}（estimate/values/*.json）。決まっていない欄は、候補の並びなら最初の値、null なら START の値を入れ、--set と
--sweep で上書きする。--sweep の組の数だけユーザー音色を作り、内蔵音色と交互に鳴らす。RANGE は 0-15、3|4、7 の形。
--truth は道具の確かめで、内蔵音色の代わりに、--set まで入れた値（--sweep の欄は values か --set の値）のユーザー音色を的にする。

比べ方: 1 音ごとに、両方の演算子を底まで落とす音（KILL）を先に鳴らして前の音の残りを消し、キーオンの間隔をエンベロープの刻みの周期
（EG_TICK）の整数倍にして、どの音も刻みの同じ所から始める。TEST の b1 で LFO は止めておく（AM・VIB はこの形では見えない）。的の音も
ユーザー音色の 8 個のレジスタを書くので、書き込みの並びは番号（30h）だけが違う。2 つの音を相互相関で標本より細かく揃え、区間（SEGMENTS）ごとに
差の電力を的の電力で割る（dB）。キーオンがエンベロープの刻みのどこに当たるかは、実チップでは書き込みの揺れで音ごとに変わり、そのたびに速い段の
形が少し変わるので、候補の 1 音ごと・区間ごとに、最も近い的の音との差を取る。的の 1 音をほかの的の音と同じに比べた差が、見分けられる限界になる。
候補の点は、限界からの差を区間と音とブロックの間で平均したもの（電力で平均すると、1 つの区間が外れただけで残りの合い方が見えなくなり、外れた
候補の順位がつかない）。点が ACCEPT の内で、最良の候補からも ACCEPT の内なら、的と区別できないとして全部を出す。1 つも無ければ、振っていない欄の
どれかが違う。模型の描画（--port MODEL:）は、キーオンの位置が 1 標本ずれた 2 つの組に分かれ、同じ組どうしなら音が一致するので、音の間は平均でなく
最も近い音を取る。

--lfo は、TEST の b1 を音ごとに音色を書く時刻に立てて LFO を止め、キーオンと同時に戻す（戻すと LFO は決まった位相からやり直す）。
LFO を動かしたまま、どの音も同じ位相から鳴るので、AM・VIB の欄も比べられる。AM の 1 周期（0.27 秒）が見えるよう、押す長さを 1 秒ほどにする。

--prime P は、どの音も下ごしらえの音色（PRIMER。--primer-set で欄を替える）で鳴らし始め、P 秒後にキーを押したまま替える（音色番号の切り替えの形）。
的は 30h を内蔵音色の番号に、候補はユーザー音色の 8 個のレジスタを候補の値にする。どちらも同じ時刻に 8 個のレジスタと 30h を書く（的は下ごしらえの値を
書き直すだけ）ので、書き込みの並びはそろう。替えた後のエンベロープは下ごしらえの段と大きさから続くので、キーオンでは鳴らない欄
（モジュレータ AR 0 の音色のモジュレータの欄）も音に出る。区間は替えた時刻から数える。PRIMER は両方の演算子を最大の大きさで減衰の段に置く
（AR 15・DR 0・SL 15。SL 0 だと持続の段に移り、替えた後の DR・SL が見えない）。
--primer-rom N は、下ごしらえを内蔵音色 N にする。候補の 8 バイトは下ごしらえの間に書いておき、替える時刻には 30h だけを書くので、的も候補も 1 回の書き込みで
一度に替わる。ユーザー音色の下ごしらえでは、的は 1 回、候補は 8 回の書き込みで替わり、YMF281 の 14（帰還 7）では台でどの候補も合わなかった（的も
ユーザー音色にした答えの分かる音では、同じ台で正解だけが残った）。N は、0.1 秒の時点でモジュレータが減衰の段にいる音色を選ぶ。

--blocks の各項は「ブロック」か「ブロック:F ナンバー」（FITOM_X の表示と同じ形）。ブロックだけなら F ナンバーは mf.FNUM。帰還 7 の音色は、F ナンバーで
雑音の多さが変わり、1 標本あたりの位相の進み方が短い周期に落ち着く音（YMF281 の 15 で 6:192・7:96・5:384）では雑音にならない。そうした音で鳴らすと、
音ごとに波形が変わらず比べられる見込み。

--use-segments 0,1 は、点を SEGMENTS のうちその番号の区間だけで数える（行には全部の区間を出す）。欄の効く時刻が分かれているときに、段を分けて振るため。
替えた直後のモジュレータはまだ減衰しておらず、大きさは M.TL と M.KSL だけで決まるので、先頭の区間だけで M.TL × M.KSL を振れる。全部の区間で 7 欄を一度に
`fit` すると、DR が違う間は TL の組の比べが当てにならず、模型の答えの分かる音で正解に戻らなかった。

--measure spec は、波形の代わりにスペクトログラム（SPEC_N 標本の窓を SPEC_HOP ずつずらし、1/6 オクターブの帯にまとめた大きさ）で比べる。位相を捨てるので、
同じ音色を鳴らしても波形が毎回変わる音（帰還の強い音、雑音）でも、大きさの並びが同じなら比べられる。音の揃え方も、波形の相互相関でなく包絡の
相互相関にする。差は区間ごとに、帯の振幅の差の 2 乗の和を的の 2 乗の和で割る（dB）。
--measure specmean は、音ごとに比べる代わりに、同じ音色の音の帯の電力を平均したスペクトログラムどうしを比べる。帰還の強い音は、同じ音色でも帯の大きさが
音ごとに −9dB ほどばらつき（YMF281 の 15 に似せた答えの分かる音）、最も近い組を取る数え方では偶然重なった組に頼ることになるため。平均の揺れは音の数で
変わるので、的の音を候補の音と同じ数ずつの組に分け、組の平均どうしの差（dB）の平均を限界、候補の平均と的の各組の平均との差の平均を候補の差とする。

    py estimate/voicefit.py fit --values V.json --patch K --port P --device N --out PREFIX [--set FIELD=V,...] [--free FIELD,...] [--blocks 2,4,6]
        [--truth] [--json OUT]

--start は、振る欄の出発点を渡す（渡さなければ START か、候補の最初の値）。--truth でも的は変えない。
--first は、欄の組を GROUPS より先にまとめて振る（含まれる GROUPS の小さい組は振らなくなる）。--range は、振る欄の候補を絞る。
組を大きくして曲が MAX_SONG_SECONDS を越えるときは、収まるまで --repeat を自動で減らす（画面に出る）。1 でも収まらない組は振らずに残し、結果の "skipped" に
名前を書くので、--range で候補を絞って回し直す。

fit は、values で決まっていない欄（と --free の欄）を GROUPS の組ごとに振り、最も差の小さい値に置き換えることを、どの組も値が動かなくなる
まで繰り返す。速さは AR・DR と KSR の両方で決まり、1 つのブロックでは分けられないので、いつも --blocks の全部のブロックで鳴らす。候補は
ブロックの間の平均で並べる。組ごとに、最後の値のまわりで区別できない値を全部出す。
M.TL は 4 段おきに振ってから最良の周りに絞るが、離れた値が同じ音に近いことがある（TL の 4 段と SL の 1 段、1 つのブロックでの KSL の減り）。M.SL・M.KSL と
一緒に振るときは、いまの値とそうなる組を、絞った幅の外でも足す（with_ridge）。

    py estimate/voicefit.py check --values V.json --patch K --port P --device N --out REC.wav [--set FIELD=V,...] [--blocks 4] [--hold 1.5]
        [--truth] [--json OUT]

check は、values の値と、AM・VIB を除くどれか 1 つの欄だけを 1 段ずらした音色を並べて鳴らす。values の値だけが的と合えば、ほかの欄で埋め合わせた
見かけの一致ではなく、ずらして外れた欄の全部がその録音で確かめられる。
"""
import argparse
import itertools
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
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402

R = mf.R
# チップの標本。0 でない最も遅い速さ（4〜7）で、エンベロープの増え方の模様が一巡する長さ。半分の 8192 では、キーオンの番号の偶数と奇数で同じ音色の形が
# 変わり（YM2413B の 15 で、偶数どうし −31dB、偶数と奇数 −26dB）、内蔵音色と候補が並び順で偶数と奇数に分かれた曲では、正しい値が外れて見える
EG_TICK = 16384
NOTE_TICKS = 3
KILL = dict(mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63, "M.AR": 15, "M.DR": 15, "M.SL": 15,
                             "M.EG": 0, "M.RR": 15, "C.AR": 15, "C.DR": 15, "C.SL": 15, "C.EG": 0, "C.RR": 15})
KILL_ON, KILL_OFF, SETUP, KEY_ON = 0.01, 0.06, 0.14, 0.2     # 1 音の枠の頭から
HOLD = 0.45
SEGMENTS = [(0.0, 0.003), (0.003, 0.01), (0.01, 0.04), (0.04, 0.15), (0.15, 0.44), (0.45, 0.6)]
SEARCH = 0.1                         # 予定の時刻からのずれを探す幅（SPFM の台の書き込みは 70ms 遅れることがある）
# 点がこの内なら区別できないとする。模型は、正しい値でも同じ組の音に当たらない区間が残ることがあり（VRC7 の 7 で +2.4、次点 +28.5）、広く取る
ACCEPT = {True: 6.0, False: 1.5}
SHOWN = 8
BELOW = -3.0                         # 限界より近いのは偶然なので、1 つの区間でこれより良い点は付けない
# 模型の描画は 16 ビットの WAV で、音の一致した組の差は −78〜−104dB、違う組は −66dB より上に出た（VRC7 の 5・8）
MODEL_LIMIT = -72.0
SEGMENT_FLOOR = -75.0
# 測れていない欄の出発点。0 から始めると、減衰しない・立ち上がらない音になって、持続の大きさから違ってしまう
START = {"M.AR": 12, "M.DR": 8, "C.AR": 12, "C.DR": 8}
# 振る順。持続の大きさに効く欄が外れていると、アタックと減衰の速さの候補がどれも全部の区間で外れて並ばないので、先に振る。
# (SL, RR) は EG 0 の音色で、SL に着いた後に RR で下がり続けるための組（無いと、模型の答えの分かる音で SL 12・RR 5 に止まった。正解は 5・6）
# C.KSL は、外れているとブロックごとに音全体の大きさがずれ、ほかのどの組の比べもずれるので、いちばん先に振る
GROUPS = [("C.KSL",), ("M.SL", "M.TL"), ("M.RR", "M.TL"), ("M.KSL", "M.TL"), ("M.FB", "M.TL"), ("M.DR", "M.KR"), ("M.AR", "M.KR"), ("M.DR", "M.SL"), ("M.EG", "M.RR"),
          ("M.SL", "M.RR"), ("C.AR", "C.KR"), ("C.DR", "C.SL"), ("C.EG", "C.RR"), ("C.SL", "C.RR")]
MAX_PASSES = 4
FIRST_GROUPS = []                    # --first の組（GROUPS の前に振る。含まれる小さい組は振らなくなる）
RANGES = {}                          # --range で絞った欄の候補
# 候補がこれより多い欄（M.TL の 64）は、組で振る前に COARSE_STEP おきに振り（候補の少ない組の相手とは組で）、最良の周りの ±COARSE_STEP に絞る
COARSE_OVER = 16
COARSE_STEP = 4
# TL の 4 段と SL の 1 段はどちらも 3dB。モジュレータの DR が速いと、下がりきった後は TL + 4 × SL の等しい値が同じ音になり、頭の数 ms でしか分かれない。粗い段は
# SL を出発点のまま振るので、SL が違うと正しい TL が絞った幅の外に残る（YM2413B の 11 の SL 1・TL 3 が、SL 0・TL 8 の周りの 4〜12 から外れた）
TL_PER_SL = 4
RIDGE = 2                            # その並びの、前後に足す TL の段
# KSL 2 の、ブロック 7 での減り（dB）。F ナンバーの上位 4 ビットごと。ブロックが 1 つ下がるごとに 3dB 小さくなり、0 で止まる。KSL 1 は半分、KSL 3 は倍
KSL_DB = (0, 9, 12, 13.875, 15, 16.125, 16.875, 17.625, 18, 18.75, 19.125, 19.5, 19.875, 20.25, 20.625, 21)
KSL_SCALE = (0, 0.5, 1, 2)
TL_DB = 0.75
# 1 回の曲の長さの上限（秒）。模型の描画の比べは曲 1 秒あたり約 9MB を使い（624 秒の曲で山が 5.5GB）、1024 音色の組（約 9000 秒）は 6 時間進まなかった
MAX_SONG_SECONDS = 1200
UNSEEN = {"C.AM", "C.PM", "M.AM", "M.PM"}     # LFO を止めたこの形では見えない（--lfo なら見える）
LFO = False
USE_SEGMENTS = None                  # 点を数える区間の番号（None なら全部）
PRIME = 0.0
PRIMER_ROM = None
PRIMER = dict(mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 20, "M.SL": 15, "C.SL": 15})
# 候補が少ないときも、候補の音をこれだけ鳴らす。模型は、音が少ないと同じ組（上）に当たらない。実チップは、音の間の平均の揺れを減らす
MIN_NOTES = {True: 60, False: 64}
QUIET = -50.0                        # 的の音の山からこれより小さい区間は比べない（dB）
HIGHPASS = 30.0
SPEC_N, SPEC_HOP = 512, 128
SPEC_LOW, SPEC_HIGH, SPEC_STEP = 150.0, 20000.0, 2 ** (1 / 6)
ENV_SMOOTH = 0.00025                 # 秒。包絡で揃えるときの均し
LATE_KEY = 1.5                       # ms
USELESS = -10.0                      # 的どうしの差がこれより大きい区間は比べない（dB）


class SongTooLong(SystemExit):
    """曲が MAX_SONG_SECONDS を越える"""


def set_hold(hold):
    """押す長さを変え、区間と音の間隔を合わせる。既定の 0.45 秒では、ゆっくり下がる音色の SL に着くところが見えない"""
    global HOLD, SEGMENTS, NOTE_TICKS
    HOLD = hold
    middle = [(0.15, 0.44)] if hold < 0.8 else [(0.15, 0.44), (0.44, (0.44 + hold) / 2), ((0.44 + hold) / 2, hold - 0.01)]
    SEGMENTS = SEGMENTS[:4] + middle + [(hold, hold + 0.15)]
    NOTE_TICKS = int(np.ceil((KEY_ON + PRIME + hold + 0.16) * mf.RATE / EG_TICK))


def parse_range(s):
    if "|" in s:
        return [int(v) for v in s.split("|")]
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(s)]


def base_voice(values, k):
    v = {}
    for name in op.FIELDS:
        x = values[str(k)][name]
        v[name] = START.get(name, 0) if x is None else (x[0] if isinstance(x, list) else x)
    return v


def block_fnum(blk):
    """--blocks の 1 項（数か (ブロック, F ナンバー)）から (ブロック, F ナンバー)"""
    return blk if isinstance(blk, tuple) else (blk, mf.FNUM)


def block_label(blk):
    return f"{blk[0]}:{blk[1]}" if isinstance(blk, tuple) else str(blk)


def song(target, voices, blocks, repeat, rom_repeat, lfo=False):
    """的（番号か音色）と voices を混ぜて鳴らす。的は全体に均して置く。(曲, [(voices の番号か -1, ブロック, 予定のキーオン)])"""
    order = [j for _ in range(repeat) for j in range(len(voices))]
    step = max(1, len(order) // rom_repeat)
    mixed = []
    for i, j in enumerate(order):
        if i % step == 0:
            mixed.append(-1)
        mixed.append(j)
    mixed += [-1] * max(1, rom_repeat - mixed.count(-1))
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00)]
    kill = op.encode(KILL)
    plan = []
    s0 = round((mf.HW_LEAD + KEY_ON) * mf.RATE)
    n = -NOTE_TICKS

    def tick_of(sample):
        """チップの sample 番目の標本に当たる VGM の時刻（vgm2wav の丸め方）。VGM の刻みの方が粗く、当たらない標本がある"""
        for v in (int(sample * R / mf.RATE) + d for d in (-1, 0, 1, 2)):
            if round(v * mf.RATE / R) == sample:
                return v
        return None

    for blk in blocks:
        b, fnum = block_fnum(blk)
        key = (b << 1) | (fnum >> 8)
        for j in mixed:
            n += NOTE_TICKS
            while True:
                on, sw = tick_of(s0 + n * EG_TICK), tick_of(s0 + n * EG_TICK + round(PRIME * mf.RATE))
                off = tick_of(s0 + n * EG_TICK + round((PRIME + HOLD) * mf.RATE))
                if on is not None and sw is not None and off is not None:
                    break
                n += 1
            regs = op.encode(target if isinstance(target, dict) else voices[0]) if j < 0 else op.encode(voices[j])
            number = 0 if j >= 0 or isinstance(target, dict) else target
            at = lambda s: on + round((s - KEY_ON) * R)     # noqa: E731
            ev += [(at(0), i, v) for i, v in enumerate(kill)] + [(at(0), 0x30, 0x0F), (at(0), 0x10, fnum & 0xFF), (at(0), 0x20, key)]
            ev += [(at(KILL_ON), 0x20, 0x10 | key), (at(KILL_OFF), 0x20, key)]
            if PRIME and PRIMER_ROM is not None:
                ev += [(at(SETUP), i, v) for i, v in enumerate(regs)] + [(at(SETUP), 0x30, PRIMER_ROM << 4), (sw, 0x30, number << 4)]
            elif PRIME:
                primer = op.encode(PRIMER)
                ev += [(at(SETUP), i, v) for i, v in enumerate(primer)] + [(at(SETUP), 0x30, 0x00)]
                ev += [(sw, i, v) for i, v in enumerate(primer if number else regs)] + [(sw, 0x30, number << 4)]
            else:
                ev += [(at(SETUP), i, v) for i, v in enumerate(regs)] + [(at(SETUP), 0x30, number << 4)]
            if lfo:
                ev += [(at(SETUP), 0x0F, 0x02), (on, 0x0F, 0x00)]
            ev += [(on, 0x20, 0x10 | key), (off, 0x20, key)]
            plan.append((j, blk, sw / R))
    end = plan[-1][2] + NOTE_TICKS * EG_TICK / mf.RATE
    ev.append((round(end * R), 0x0F, 0x00))
    return mf.write_events(ev, end), plan


def highpass(x, rate):
    X = np.fft.rfft(x)
    X[np.fft.rfftfreq(len(x), 1 / rate) < HIGHPASS] = 0
    return np.fft.irfft(X, len(x))


def cut(x, rate, t, span):
    i = int(round(t * rate))
    seg = np.zeros(int(span * rate))
    a, b = max(0, i), min(len(x), i + len(seg))
    seg[a - i:b - i] = x[a:b]
    return seg


def lag_of(ref, seg, rate):
    """seg が ref より何標本遅れているか（標本より細かく）。ref・seg は同じ長さ"""
    n = 1
    while n < 2 * len(ref):
        n *= 2
    X = np.fft.rfft(seg, n) * np.conj(np.fft.rfft(ref, n))
    c = np.fft.irfft(X, n)
    m = int(SEARCH * rate)
    idx = np.r_[0:m + 1, n - m:n]
    p = int(idx[np.argmax(c[idx])])
    best = float(p - n if p > n // 2 else p)
    keep = np.abs(X) > 1e-6 * np.abs(X).max()
    X, f = X[keep], np.flatnonzero(keep) / n
    for width in (0.5, 0.05):
        taus = best + width * np.array([-1.0, 0.0, 1.0])
        y = [float(np.sum((X * np.exp(2j * np.pi * f * tau)).real)) for tau in taus]
        d = y[0] - 2 * y[1] + y[2]
        if d < 0:
            best = float(np.clip(best + 0.5 * width * (y[0] - y[2]) / d, taus[0], taus[2]))
    return best


def shifted(x, rate, t, span, lag):
    """x の t + lag 標本から span 秒（lag は標本より細かい）"""
    i = int(np.floor(lag))
    frac = lag - i
    pad = 64
    seg = cut(x, rate, t + (i - pad) / rate, span + 2 * pad / rate)
    if frac > 1e-6:
        n = len(seg)
        seg = np.fft.irfft(np.fft.rfft(seg) * np.exp(2j * np.pi * np.fft.rfftfreq(n) * frac), n)
    return seg[pad:pad + int(span * rate)]


def segment_errors(ref, seg, rate):
    """区間ごとの、差の電力 ÷ 的の電力（dB）。的が小さすぎる区間は None"""
    peak = float(np.max(np.abs(ref))) + 1e-12
    out = []
    for a, b in SEGMENTS:
        r, s = ref[int(a * rate):int(b * rate)], seg[int(a * rate):int(b * rate)]
        p = float(np.mean(r ** 2))
        out.append(None if 10 * np.log10(p / peak ** 2 + 1e-20) < QUIET else 10 * float(np.log10(np.mean((r - s) ** 2) / p + 1e-12)))
    return out


def envelope(seg, rate):
    """揃えるための包絡（ENV_SMOOTH 秒の実効値）"""
    w = max(1, int(ENV_SMOOTH * rate))
    return np.sqrt(np.convolve(seg * seg, np.ones(w) / w, mode="same"))


def bands(seg, rate):
    """(窓の真ん中の時刻, 窓 × 帯の振幅)。窓は seg の頭を真ん中にするところから始める"""
    pad = np.concatenate([np.zeros(SPEC_N // 2), seg, np.zeros(SPEC_N // 2)])
    frames = np.lib.stride_tricks.sliding_window_view(pad, SPEC_N)[::SPEC_HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(SPEC_N), axis=1)) ** 2
    f = np.fft.rfftfreq(SPEC_N, 1 / rate)
    edges = [SPEC_LOW]
    while edges[-1] * SPEC_STEP <= min(SPEC_HIGH, rate / 2):
        edges.append(edges[-1] * SPEC_STEP)
    cols = [power[:, (f >= lo) & (f < hi)].sum(axis=1) for lo, hi in zip(edges, edges[1:]) if ((f >= lo) & (f < hi)).any()]
    return np.arange(len(frames)) * SPEC_HOP / rate, np.sqrt(np.stack(cols, axis=1))


def spec_errors(ref, seg, rate):
    """segment_errors のスペクトログラム版"""
    t, a = ref
    _, b = seg
    peak = float((a ** 2).sum(axis=1).max()) + 1e-20
    out = []
    for lo, hi in SEGMENTS:
        sel = (t >= lo) & (t < hi)
        if not sel.any():
            out.append(None)
            continue
        p = float((a[sel] ** 2).sum(axis=1).mean())
        out.append(None if 10 * np.log10(p / peak + 1e-20) < QUIET else 10 * float(np.log10(((a[sel] - b[sel]) ** 2).sum() / (a[sel] ** 2).sum() + 1e-12)))
    return out


def mean_bands(items):
    """bands の並びの、帯の電力の平均（時刻はそろっている）"""
    t = items[0][0]
    return t, np.sqrt(np.mean([a ** 2 for _, a in items], axis=0))


def compare(x, rate, plan, b, n_voices, exact, measure="wave"):
    """ブロック b の音を比べる。(的の区間ごとの限界 dB, 候補 × 区間の差 dB)。小さすぎて比べない区間は nan。exact は模型の描画"""
    span = SEGMENTS[-1][1]
    notes = [(j, t) for j, bb, t in plan if bb == b]
    first = cut(x, rate, next(t for j, t in notes if j < 0), span)
    if measure in ("spec", "specmean"):
        lags = [lag_of(envelope(first, rate), envelope(cut(x, rate, t, span), rate), rate) for _, t in notes]
    else:
        lags = [lag_of(first, cut(x, rate, t, span), rate) for _, t in notes]
    # ずれは最初の音から測る。最初の音自身が遅れて鳴ると、区間の位置が全部の音で同じだけずれるので、ずれの中央値（ほとんどの音は予定どおりに
    # 鳴る）を 0 に直す
    middle = float(np.median(lags))
    by = {}
    for (j, t), lag in zip(notes, lags):
        seg = shifted(x, rate, t, span, round(lag - middle) if exact else lag - middle)
        by.setdefault(j, []).append(bands(seg, rate) if measure in ("spec", "specmean") else seg)
    errors = spec_errors if measure in ("spec", "specmean") else segment_errors
    if measure == "specmean":
        roms = by[-1]
        # 組は的の半分までの大きさにする（組が 2 つ以上ないと限界が出ない）
        n = min(min(len(by[v]) for v in range(n_voices)), len(roms) // 2)

        def chunks(items):
            return [mean_bands(items[i:i + n]) for i in range(0, len(items) - n + 1, n)]

        def err(a, c):
            return np.array([np.nan if e is None else e for e in errors(a, c, rate)])
        groups = chunks(roms)
        lim = np.mean([err(g, h) for g, h in itertools.combinations(groups, 2)], axis=0)
        cands = [np.mean([err(g, c) for g in groups for c in chunks(by[v])], axis=0) for v in range(n_voices)]
        return np.maximum(lim, SEGMENT_FLOOR), np.array([np.maximum(c, SEGMENT_FLOOR) for c in cands])

    def nearest(seg, refs):
        rows = np.array([[np.nan if e is None else e for e in errors(r, seg, rate)] for r in refs])
        return np.maximum(rows.min(axis=0), SEGMENT_FLOOR)

    roms = by[-1]
    own = np.array([nearest(r, roms[:i] + roms[i + 1:]) for i, r in enumerate(roms)])
    if not exact:
        # 帰還で音ごとに波形がまるで変わる音色（YMF281 の 15）は、的どうしも似ていない。そういう区間は何も見分けないので使わない
        own[:, np.median(own, axis=0) > USELESS] = np.nan
    cands = [np.array([nearest(s, roms) for s in by[v]]) for v in range(n_voices)]
    if exact:
        pick = lambda rows: rows[int(np.argmin(np.nanmean(rows, axis=1)))]     # noqa: E731
        return np.maximum(pick(own), MODEL_LIMIT), np.array([pick(c) for c in cands])
    return np.median(own, axis=0), np.array([c.mean(axis=0) for c in cands])


def show(row):
    return " ".join("   -  " if np.isnan(v) else f"{v:6.1f}" for v in row)


def find_shift(x, rate, plan):
    """録音と曲の時刻のずれ（秒）。1ms ごとの大きさの立ち上がりを、予定のキーオンで足し合わせて最大の所（modstage.find_shift と同じ）"""
    import modstage
    return modstage.find_shift(x, rate, sorted(t for _, _, t in plan))


def drop_late(plan, wav, log):
    """キーオンか離す書き込みを LATE_KEY を超えて遅れて送った音を plan から外す。送った時刻の記録（vgm2hw の --late-log）だけで決め、音の合い方は見ない。
    全部の音が外れる候補は、外さずに残す"""
    path = wav.with_suffix(".late.json")
    if not path.exists():
        return plan
    late = np.array([t for t, ms in json.loads(path.read_text(encoding="utf-8")) if ms > LATE_KEY])
    if not len(late):
        return plan

    def bad(t):
        return any(np.abs(late - u).min() < 0.001 for u in (t - PRIME, t, t + HOLD))
    marks = [bad(t) for _, _, t in plan]
    left = {(j, b) for (j, b, _), m in zip(plan, marks) if not m}
    kept = [p for p, m in zip(plan, marks) if not m or p[:2] not in left]
    if len(kept) < len(plan):
        log(f"    {len(plan) - len(kept)} of {len(plan)} notes dropped: their key-on or key-off was sent more than {LATE_KEY} ms late")
    return kept


def seconds_of(plan):
    return plan[-1][2] + NOTE_TICKS * EG_TICK / mf.RATE


def is_model(port):
    return port.upper().startswith("MODEL:")


def measure(target, voices, port, device, out, blocks, repeat, rom_repeat, log, how="wave"):
    """voices を的と比べる。(点の並び（限界からの差 dB。小さいほど近い）, 行を出す関数, 限界)。比べられない音色なら点は None"""
    sg, plan = song(target, voices, blocks, repeat, rom_repeat, LFO)
    if seconds_of(plan) > MAX_SONG_SECONDS:
        raise SongTooLong(f"the song would be {seconds_of(plan):.0f} s (more than MAX_SONG_SECONDS {MAX_SONG_SECONDS}); narrow the ranges or lower --repeat")
    wav = Path(out)
    mf.record_if_needed(sg, wav, port, device)
    rate, x = hwcheck.read_wav(str(wav))
    x = np.asarray(x, dtype=float)
    x = highpass(x - np.median(x), rate)
    plan = drop_late(plan, wav, log)
    shift = find_shift(x, rate, [(j, b, t - PRIME) for j, b, t in plan])
    plan = [(j, b, t + shift) for j, b, t in plan]
    per = {b: compare(x, rate, plan, b, len(voices), is_model(port), how) for b in blocks}
    for b in blocks:
        log(f"    block {block_label(b)}: limit {show(per[b][0])} dB")
    limit = {block_label(b): [None if np.isnan(v) else float(v) for v in per[b][0]] for b in blocks}
    # 的どうしが揃わないブロックは外す（帰還 7 の音色は、位相の進み方が同じでもブロックで落ち着き方が違う。YMF281 の 15 の 5:384）
    dropped = [b for b in blocks if np.isnan(per[b][0]).all()]
    blocks = [b for b in blocks if b not in dropped]
    if dropped:
        log(f"    the target does not repeat its own waveform in block {', '.join(block_label(b) for b in dropped)}; "
            + ("counting the other blocks" if blocks else "it cannot be compared"))
    if not blocks:
        return None, None, limit
    use = slice(None) if USE_SEGMENTS is None else USE_SEGMENTS
    points = np.array([[np.nanmean(np.maximum(per[b][1][v] - per[b][0], BELOW)[use]) for b in blocks] for v in range(len(voices))])

    def line(v):
        return f"{points[v].mean():+5.1f} dB; " + "; ".join(f"b{block_label(b)} {points[v][i]:+.1f} ({show(per[b][1][v])})" for i, b in enumerate(blocks))

    line.points = points
    # 区間ごとに読む呼び出し側（race.py）のために、ブロックごとの (限界, 候補ごとの区間の値) と区間の時刻を持たせる
    line.per = {block_label(b): (per[b][0], per[b][1]) for b in blocks}
    line.segments = list(SEGMENTS)
    return points.mean(axis=1), line, limit


def fitting_repeat(target, voices, blocks, repeat, rom_repeat, log):
    """曲が MAX_SONG_SECONDS に収まる、repeat 以下で最も大きい繰り返し（最小は 1）"""
    asked = repeat
    while repeat > 1 and seconds_of(song(target, voices, blocks, repeat, rom_repeat, LFO)[1]) > MAX_SONG_SECONDS:
        repeat -= 1
    if repeat < asked:
        log(f"    each voice sounds {repeat} times, not {asked}: the song has to stay under {MAX_SONG_SECONDS} s")
    return repeat


def ksl_steps(ksl, blk):
    """KSL の減りを TL の段で数えたもの（端数あり）"""
    b, fnum = block_fnum(blk)
    return KSL_SCALE[ksl] * max(0.0, KSL_DB[fnum >> 5] - 3 * (7 - b)) / TL_DB


def with_ridge(sweeps, voice, full, blocks):
    """sweeps の全部の組と、voice と同じ音に近い、離れた TL の組。full は絞る前の候補。
    - M.SL と M.TL を振るとき: voice を通る TL + TL_PER_SL × SL の等しい並びの前後
    - M.KSL と M.TL を振るとき: blocks のどれか 1 つで、TL と KSL の減りの和が voice と等しい組。voice がその 1 つだけで合っていれば、正しい値はこの中にある"""
    names = [n for n, _ in sweeps]
    combos = list(itertools.product(*[r for _, r in sweeps]))
    if "M.TL" not in names:
        return combos
    j, more = names.index("M.TL"), []
    if "M.SL" in names:
        i = names.index("M.SL")
        more += [(c, voice["M.TL"] - TL_PER_SL * (c[i] - voice["M.SL"]) + d) for c in combos for d in range(-RIDGE, RIDGE + 1)]
    if "M.KSL" in names:
        i = names.index("M.KSL")
        level = {(c, b): voice["M.TL"] + ksl_steps(voice["M.KSL"], b) - ksl_steps(c[i], b) for c in combos for b in blocks}
        more += [(c, int(r(v))) for (c, _), v in level.items() for r in (np.floor, np.ceil)]
    return list(dict.fromkeys(combos + [c[:j] + (tl,) + c[j + 1:] for c, tl in more if tl in full["M.TL"]]))


def sweep(target, voice, sweeps, port, device, out, blocks, repeat, rom_repeat, log, how="wave", combos=None):
    """voice の sweeps の欄を振った音を、的と比べる。combos を渡せば、全部の組の代わりにその組を鳴らす。
    {'ok': 的と区別できない組, 'best': 最良の組, 'over': 最良の点, …}"""
    names = [n for n, _ in sweeps]
    combos = combos or list(itertools.product(*[r for _, r in sweeps]))
    voices = [dict(voice, **dict(zip(names, c))) for c in combos]
    log(f"  {len(voices)} voices over {names}")
    repeat = fitting_repeat(target, voices, blocks, max(repeat, -(-MIN_NOTES[is_model(port)] // len(voices))), rom_repeat, log)
    mean, line, limit = measure(target, voices, port, device, out, blocks, repeat, rom_repeat, log, how)
    if mean is None:
        return {"names": names, "ok": [], "best": [voice[m] for m in names], "over": float("inf"), "all": [], "limit": limit}
    order = np.argsort(mean, kind="stable")
    for v in order[:SHOWN]:
        log(f"    {dict(zip(names, combos[v]))} {line(v)}")
    best = float(mean[order[0]])
    accept = ACCEPT[is_model(port)]
    ok = [combos[v] for v in order if mean[v] <= accept and mean[v] <= best + accept]
    log(f"    not distinguishable from the target: {[dict(zip(names, c)) for c in ok]}" if ok else "    no voice matches the target")
    return {"names": names, "ok": [list(c) for c in ok], "best": list(combos[order[0]]), "over": best,
            "all": [[list(c), float(o)] for c, o in zip(combos, mean)], "limit": limit}


def check(target, voice, port, device, out, blocks, repeat, rom_repeat, log, how="wave"):
    """voice と、欄を 1 つだけ 1 段ずらした音を的と比べる。voice だけが合えば、ずらした欄は全部、この録音で確かめられる"""
    moves = [(None, None)] + [(n, u) for n in op.FIELDS if n not in UNSEEN for u in op.neighbors(voice, n)]
    voices = [voice if n is None else dict(voice, **{n: u}) for n, u in moves]
    # 確かめる音色そのものは、ずらした音色と同じ数では揺れが残るので、3 回ぶん入れる
    voices += [voice, voice]
    log(f"  {len(voices)} voices: the estimate and its one-step neighbours")
    mean, line, limit = measure(target, voices, port, device, out, blocks, repeat, rom_repeat, log, how)
    if mean is None:
        return {"over": float("inf"), "same": [], "moves": [], "limit": limit}
    # ブロックごとに 3 つの写しの中央値を取り、ブロックの間で平均して判定する。写しの平均では、1 音が全部の区間で外れただけで外れる
    # （YM2423 の 12 の h12 で写しの 1 つがブロック 4 で、YMF281 の 12 の k12 で写し 2 がブロック 4、写し 3 がブロック 2 で、8〜20dB 外れた。
    # 書き込みの遅れが 1 音に当たった見込み）
    copies = [float(mean[0]), float(mean[-2]), float(mean[-1])]
    own = float(np.median(line.points[[0, -2, -1]], axis=0).mean())
    log(f"    the estimate {own:+.1f} dB (copies {', '.join(f'{c:+.1f}' for c in copies)}); {line(0)}")
    log(f"      copy 2: {line(len(voices) - 2)}")
    log(f"      copy 3: {line(len(voices) - 1)}")
    accept = ACCEPT[is_model(port)]
    rows = sorted(((float(mean[i]), n, u, i) for i, (n, u) in enumerate(moves) if n is not None), key=lambda r: r[0])
    for m, n, u, i in rows[:SHOWN]:
        log(f"    {n} {voice[n]} -> {u}: {line(i)}")
    same = [[n, u] for m, n, u, i in rows if m <= max(accept, own + accept)]
    seen = sorted({n for n in op.FIELDS if n not in UNSEEN} - {n for n, _ in same})
    log(f"    {'the estimate matches' if own <= accept else 'THE ESTIMATE DOES NOT MATCH'}; one-step changes that sound the same: "
        + (", ".join(f"{n} {u}" for n, u in same) or "none"))
    log(f"    fields fixed by this recording: {', '.join(seen)}")
    return {"over": own, "copies": copies, "matches": own <= accept, "same": same, "moves": [[n, u, m] for m, n, u, _ in rows], "limit": limit, "voice": voice}


def allowed(values, k, name):
    x = values[str(k)][name]
    return x if isinstance(x, list) else list(range(op.size(name)))


def fit(values, k, voice, target, free, port, device, out, blocks, repeat, rom_repeat, log, how="wave"):
    groups = []
    for g in FIRST_GROUPS + GROUPS:
        names = tuple(m for m in g if m in free)
        if names and names not in groups:
            groups.append(names)
    groups = [g for g in groups if not any(set(g) < set(h) for h in groups)]
    full = {m: RANGES.get(m, allowed(values, k, m)) for m in free}
    ranges = dict(full)
    wide = sorted(m for m in free if len(full[m]) > COARSE_OVER)

    def near(m):
        return [u for u in full[m] if abs(u - voice[m]) <= COARSE_STEP]

    def widened(m):
        """値が絞った幅の端か外にあれば、その周りを足した幅。前の幅は残す（ほかの欄が違ううちの最良に付いて動くと、正しい値を外へ出すことがある）"""
        return ranges[m] if ranges[m][0] < voice[m] < ranges[m][-1] else sorted({*ranges[m], *near(m)})

    def voices_of(names, combos):
        return {tuple(sorted(dict(voice, **dict(zip(names, c))).items())) for c in combos}
    for c, m in enumerate(wide):
        partners = list(dict.fromkeys(q for g in GROUPS if m in g for q in g if q != m and q in free and len(ranges[q]) <= COARSE_STEP))
        r = sweep(target, voice, [(m, ranges[m][::COARSE_STEP])] + [(q, ranges[q]) for q in partners], port, device, f"{out}_c{c}.wav",
                  blocks, repeat, rom_repeat, log, how)
        voice = dict(voice, **dict(zip(r["names"], r["best"])))
        ranges[m] = near(m)
        log(f"  coarse {m}: {ranges[m][0]}-{ranges[m][-1]} around {voice[m]}")
    best = None
    n = 0
    last, tried, skipped = {}, {}, {}
    for step in range(MAX_PASSES):
        ran = False
        for names in groups:
            if names in skipped:
                continue
            same = names in last and last[names][0] == voice
            wider = {m: widened(m) for m in names if m in wide}
            if same and last[names][1]["ok"] and all(ranges[m] == r for m, r in wider.items()):
                continue
            ranges.update(wider)
            fixed = {m for g, (_, r) in last.items() if g != names and r["ok"] for i, m in enumerate(r["names"])
                     if len({c[i] for c in r["ok"]}) == 1 and r["ok"][0][i] == voice[m]}
            swept = [m for m in names if m not in fixed] or list(names)
            sweeps = [(m, ranges[m]) for m in swept]
            combos = with_ridge(sweeps, voice, full, blocks)
            heard = voices_of(swept, combos)
            if same and heard <= tried[names]:
                continue
            try:
                r = sweep(target, voice, sweeps, port, device, f"{out}_s{n}.wav", blocks, repeat, rom_repeat, log, how, combos)
            except SongTooLong as e:
                log(f"  {swept} is left out: {e}")
                skipped[names] = str(e)
                continue
            n += 1
            ran = True
            tried[names] = tried.get(names, set()) | heard
            now = [voice[m] for m in swept]
            # 区別できない値の中に今の値があれば動かさない（同点の間を行き来しない）
            if now not in r["ok"] and r["best"] != now:
                voice = dict(voice, **dict(zip(swept, r["best"])))
            best = r["over"]
            last[names] = (voice, r)
            log(f"  -> {dict((m, voice[m]) for m in sorted(free))}; {best:+.1f} dB from the limit")
        if not ran:
            break
    if skipped and not last:
        raise SongTooLong(next(iter(skipped.values())))
    res = {"voice": voice, "over": best, "groups": [{"names": list(r["names"]), "ok": r["ok"], "over": r["over"]} for _, r in last.values()],
           "skipped": [list(g) for g in skipped]}
    if any(not g["ok"] for g in res["groups"]):
        log("  no match: some other field is wrong")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="推定した値のユーザー音色と内蔵音色を同じチップで鳴らし、波形を比べて残りの値を選ぶ")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sweep", "fit", "check"):
        s = sub.add_parser(name)
        s.add_argument("--values", required=True)
        s.add_argument("--patch", type=int, required=True)
        s.add_argument("--set", action="append", default=[], metavar="FIELD=V")
        s.add_argument("--port", required=True)
        s.add_argument("--device", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--truth", action="store_true")
        s.add_argument("--blocks", default="4" if name == "sweep" else "2,4,6")
        s.add_argument("--repeat", type=int, default=3)
        s.add_argument("--rom-repeat", type=int, default=8)
        s.add_argument("--hold", type=float, default=HOLD, help="押す秒数")
        s.add_argument("--lfo", action="store_true", help="LFO を動かして比べる（AM・VIB も見える）")
        s.add_argument("--reuse-only", action="store_true", help="録ってある録音を読み直すだけ。使い回せなければ録らずに止まる")
        s.add_argument("--use-segments", help="点を数える区間の番号（, で並べる。SEGMENTS の番号）")
        s.add_argument("--prime", type=float, default=0.0, help="下ごしらえの音色で鳴らし始め、この秒数の後に替える")
        s.add_argument("--primer-set", default="", metavar="FIELD=V,...", help="下ごしらえの音色の欄を替える")
        s.add_argument("--primer-rom", type=int, help="下ごしらえを内蔵音色のこの番号にする（替えるときは 30h だけを書く）")
        s.add_argument("--measure", choices=["wave", "spec", "specmean"], default="wave",
                       help="波形で比べるか、スペクトログラムで比べるか（specmean は同じ音色の音を平均して比べる）")
        s.add_argument("--json")
        if name == "sweep":
            s.add_argument("--sweep", action="append", required=True, metavar="FIELD=RANGE")
        elif name == "fit":
            s.add_argument("--free", help="values で決まっていても振る欄（, で並べる）")
            s.add_argument("--start", default="", metavar="FIELD=V,...",
                           help="振る欄の出発点（粗い段の値など）。--truth でも的は変えない")
            s.add_argument("--first", action="append", default=[], metavar="FIELD,FIELD,...",
                           help="この欄の組を GROUPS より先に、まとめて振る（組の中の欄どうしの埋め合わせで別の谷に止まるとき）")
            s.add_argument("--range", action="append", default=[], metavar="FIELD=RANGE",
                           help="振る欄の候補を絞る（粗い段の区別できない値など。RANGE は 6-15、3|4 の形）")
    args = ap.parse_args(argv)

    def log(t):
        print(t, flush=True)

    global LFO, PRIME, USE_SEGMENTS, PRIMER_ROM
    mf.REUSE_ONLY = args.reuse_only
    PRIMER_ROM = args.primer_rom
    if args.use_segments:
        USE_SEGMENTS = [int(i) for i in args.use_segments.split(",")]
    if args.prime:
        PRIME = args.prime
        PRIMER.update({n: int(v) for n, v in (q.split("=") for q in args.primer_set.split(",") if q)})
    set_hold(args.hold)
    LFO = args.lfo
    if LFO:
        UNSEEN.clear()
    values = json.loads(Path(args.values).read_text(encoding="utf-8"))
    k = args.patch
    sets = {n: int(v) for n, v in (p.split("=") for s_ in args.set for p in s_.split(","))}
    voice = dict(base_voice(values, k), **sets)
    target = dict(voice) if args.truth else k
    blocks = [tuple(int(v) for v in b.split(":")) if ":" in b else int(b) for b in args.blocks.split(",")]
    log(f"patch {k}{' (truth)' if args.truth else ''}; {args.port}")
    if args.cmd == "sweep":
        sweeps = [(n, parse_range(r)) for n, r in (v.split("=") for v in args.sweep)]
        res = sweep(target, voice, sweeps, args.port, args.device, args.out, blocks, args.repeat, args.rom_repeat, log, args.measure)
    elif args.cmd == "check":
        res = check(target, voice, args.port, args.device, args.out, blocks, args.repeat, args.rom_repeat, log, args.measure)
    else:
        FIRST_GROUPS[:] = [tuple(g.split(",")) for g in args.first]
        RANGES.clear()
        RANGES.update({n: parse_range(r) for n, r in (v.split("=") for v in args.range)})
        # 値のファイルには欄のほかに "ties"（並び）と "check" があるので、音色の欄だけを見る
        free = {n for n, v in values[str(k)].items() if n in op.FIELDS and (v is None or isinstance(v, list)) and n not in sets}
        free |= set(args.free.split(",")) if args.free else set()
        free -= UNSEEN
        start = dict(voice, **{n: START.get(n, allowed(values, k, n)[0]) for n in free}) if args.truth else voice
        start = dict(start, **{n: int(v) for n, v in (p.split("=") for p in args.start.split(",") if p)})
        res = fit(values, k, start, target, free, args.port, args.device, args.out, blocks, args.repeat, args.rom_repeat, log, args.measure)
        for g in res["groups"]:
            log(f"patch {k}: {g['names']} {g['ok']}")
    if args.truth:
        res["truth"] = target
        if args.cmd == "fit":
            log("truth " + ", ".join(f"{g['names']} {'inside' if [target[m] for m in g['names']] in g['ok'] else 'OUTSIDE'}" for g in res["groups"]))
        elif args.cmd == "sweep":
            log(f"truth {'inside' if [target[m] for m in res['names']] in res['ok'] else 'OUTSIDE'}")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(res, patch=k), indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
