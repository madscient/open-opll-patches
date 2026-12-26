"""リズムの HH・SD・TOM・CYM のエンベロープを、録音の包絡と物差しのユーザー音色の包絡を比べて、実チップの上で決める。

    py analysis/rhythmfit.py run --inst TOM --port COMn --device N [--takes 2] [--truth-seed S --truths 1,2,...]
        [--out-dir DIR] [--json OUT.json]
    py analysis/rhythmfit.py summarize OUT.json

この 4 つは、リズムモードでは変調も帰還も受けない（模型の読み）ので、録音の包絡がそのまま演算子のエンベロープになる。旋律の
内蔵音色で包絡を比べる形が外れた原因（モジュレータが鳴って電力が動く）が無い。物差しは、同じチャンネルを旋律に戻して鳴らす
ユーザー音色のキャリア（モジュレータは AR = 0・TL = 63 で鳴らさない）。的（リズムの音）と物差しを同じ録音に交互に入れ、段ごとに値を振る。
比べるときは、的と物差しに同じ窓を使う（速い段は窓でなまるが、値が同じならなまり方も同じ）。
  shape:  的だけを各ブロックで REF_COUNT 音。最大の時刻、減衰の段の傾き、段の終わり（折れ線 2 本の当てはめ）とその深さ、その後の傾きを出す
  decay:  減衰の段の傾きが測れるブロックがあれば、物差しを DR = 0〜15・KSR = 0/1（SL = 15・EGT = 1）にして傾きの比で DR・KSR を決め、
          その DR で SL = 0〜15（EGT = 1 で SL に止まる）にして段の終わりの後の深さを比べる。測れなければ（段が短い）、DR・KSR・SL を
          組で振り、最大からの形で比べる
  sustain: 段の終わりの後も下がるなら EGT = 0 として RR = 0〜15 を、平らなら EGT = 1 として段の終わりの後で離して RR = 0〜15 を、
          傾きの比（傾きが測れなければ形）で比べる
  AR:     決めた値で AR = 0〜15。的の 1 音ずつと物差しを、最大より ALIGN_DB 下を越えた時刻で揃え、そこから最大までの形を比べる
  check:  決めた値の物差しと的の形全体を、HOLD 秒鳴らす音と頭から CHECK_OFF 秒で離す音で比べる。1 音ずつの組ごとに、どちらかが床より
          上の点の差の絶対値の 75% 点を取り、組の中央値が CHECK_DB を越えたら決まらないとする
TAKES 回で同じ値になり、check を通ったものだけを「決まった」とする。--truth-seed は道具の確かめで、的をリズムの音の代わりに、答えの
分かる乱数のユーザー音色（物差しと同じ形）にする。録音の間は TEST の b1 で LFO を止める。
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
import vgm  # noqa: E402

R = vgm.VGM_RATE
LEAD, GAP, REL_GAP = 0.5, 0.5, 1.0
PRE = 0.1           # 音の前に、チャンネルの値と音色を書く秒
KILL = 0.2          # 物差しの音は、次の音の書き込みのこれだけ前に RR = 15 にして消す（解放の遅い候補が次の音に漏れる）
FNUM = 290
BLOCKS = [2, 4, 6]
AR_BLOCKS = [4, 6]
REF_COUNT = 4
STAGE_REFS = 2
HOLD = 0.3
SPAN_END = 0.25     # 最大から形を見る長さ（HOLD より前で終える）
VOLUME = 4
ONSET_DB = 15.0
QUIET_DB = 15.0
QUIET_S = 0.05
QUIET_FRAC = 0.9
FIND_DB = 20.0
FLOOR_MARGIN = 10.0
GUARD = 0.003
MIN_SPAN = 0.006
FLAT = 20.0          # 段の終わりの後の傾きがこれ（dB/秒）より小さければ、平ら（EGT = 1）
KNEE_FIT = 1.5
KNEE_CHANGE = 0.4
FAST_DROP = 3.0
FAST_RATIO = 3.0
MATCH_RATIO = 1.43
SL_AFTER = 0.015
REL_AFTER = 0.03
ALIGN_DB = 20.0
SHAPE_AFTER = 0.01
SL_BAND = (-1, 2)    # 組で振るときの SL の幅（段の終わりの深さから読んだ値に対して）。速い段は窓でなまって浅く見える
OFF_FLOOR = 3.0      # 形を比べるとき、片方だけが床に沈んだ点 1 つあたりの罰（dB の 2 乗）
CUTS = [0, 1000, 2000, 3000, 4000, 6000]   # 高域通過の切り目の候補（Hz）
MATCH_S = 0.015      # 予定のずれを数えるとき、頭がこれより近ければ合ったとする
TRACK_S = 0.25       # 音ごとに頭を追う幅（音の間は 0.3 秒以上ある）
TRACK_N = 5
ANCHOR_DB = 3.0
ANCHOR_S = 0.08
OUTLIER_S = 0.03
TRACK_AGREE = 3
CHECK_DB = 1.5
CHECK_OFF = 0.015
HEADROOM = 20.0
CHECK_COUNT = 3
TIE = 2.0            # 形で選ぶとき、次点の誤差が最良のこれ倍より小さければ決まらない
TIE_FLOOR = 0.05     # 誤差がこれより小さい所では、比ではなくこの値を基準にする（両方ほぼ 0 のとき）
STEP = 0.00025

# 楽器 → (0Eh のビット, チャンネル, 音量のレジスタの上の 4 ビットか)。HH・TOM はモジュレータの側で、音量は 37h・38h の上の 4 ビット
INST = {"HH": (0x01, 7, True), "SD": (0x08, 7, False), "TOM": (0x04, 8, True), "CYM": (0x02, 8, False)}
# 物差しの MULT。TOM は録音の周波数（チャンネルの 5 倍）に合わせ、アナログ段の周波数特性を揃える。雑音の 3 つは揃えられないので、
# 低いブロックでも窓に周期が入る 4 倍にする
RULER_ML = {"TOM": 5, "HH": 4, "SD": 4, "CYM": 4}
NOISY = {"HH", "SD", "CYM"}
MOD_SLOT = {"HH", "TOM"}
RULER_BASE = {"M.AM": 0, "M.PM": 0, "M.EG": 0, "M.KR": 0, "M.ML": 1, "C.AM": 0, "C.PM": 0, "C.EG": 1, "C.KR": 0, "C.ML": 1,
              "M.KSL": 0, "M.TL": 63, "C.KSL": 0, "C.DC": 0, "M.DM": 0, "M.FB": 0,
              "M.AR": 0, "M.DR": 0, "C.AR": 15, "C.DR": 0, "M.SL": 0, "M.RR": 0, "C.SL": 15, "C.RR": 7}
NAMES = (("AR", "C.AR"), ("DR", "C.DR"), ("SL", "C.SL"), ("RR", "C.RR"), ("EGT", "C.EG"), ("KSR", "C.KR"))


def base_hz(block):
    return FNUM * (hwcheck.CLOCK / 72) * 2 ** (block - 1) / 2 ** 18


def window(inst, block):
    """包絡を取る窓（秒）。的と物差しで同じものを使う。正弦波は物差しの 2 周期（最短 1ms）、雑音の音は 3ms"""
    if inst in NOISY:
        return 0.003
    return max(0.001, 2 / (base_hz(block) * RULER_ML[inst]))


def ruler(inst, values):
    return dict(RULER_BASE, **{"C.ML": RULER_ML[inst]}, **values)


def make_song(inst, notes, truth=None):
    """notes: [(種類, ブロック, ユーザー音色の値, 離す秒, 次の音までの間)]。種類は "target"（リズムの音。truth があればそのユーザー音色）と
    "ruler"。"""
    bit, ch, high = INST[inst]
    vol_reg = 0x30 + ch
    rhythm_vol = (VOLUME << 4 | 15) if high else (15 << 4 | VOLUME)
    events = [(0, 0x0F, 0x02), (0, 0x0E, 0x20), (0, 0x36, 15), (0, 0x37, 0xFF), (0, 0x38, 0xFF)]
    t = LEAD
    for kind, block, values, hold, gap in notes:
        key = (block << 1) | (FNUM >> 8)
        pre = round((t - PRE) * R)
        for c in (6, 7, 8):
            events += [(pre, 0x10 + c, FNUM & 0xFF), (pre, 0x20 + c, key)]
        if kind == "target" and truth is None:
            events += [(pre, 0x0E, 0x20), (pre, vol_reg, rhythm_vol),
                       (round(t * R), 0x0E, 0x20 | bit), (round((t + hold) * R), 0x0E, 0x20)]
        else:
            patch = truth if kind == "target" else ruler(inst, values)
            events += [(pre, 0x0E, 0x00), (pre, vol_reg, VOLUME)] + [(pre, i, v) for i, v in enumerate(op.encode(patch))]
            events += [(round(t * R), 0x20 + ch, 0x10 | key), (round((t + hold) * R), 0x20 + ch, key)]
            kill = op.encode(dict(patch, **{"C.EG": 1, "C.RR": 15}))
            events += [(round((t + hold + gap - PRE - KILL) * R), i, v) for i, v in enumerate(kill)]
        t += hold + gap
    events.append((round(t * R), 0x0F, 0x00))
    events.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", hwcheck.CLOCK)
    for tt, reg, val in events:
        w.wait(tt - w.time)
        w.write(reg, val)
    w.wait(round(t * R) - w.time)
    return w


class Take:
    """録音 1 本。音ごとの頭の時刻と、電力（dB）を引く関数"""

    def __init__(self, path, notes, band_of=None):
        """band_of(種類, ブロック) は、その音の曲線を取る高域通過の切り目（Hz。0 は掛けない）か "auto"（的の頭と雑音の比が最もよい切り目）"""
        rate, x = hwcheck.read_wav(path)
        x = x - np.median(x)
        self.rate = rate
        self.notes = notes
        self.e = np.concatenate([[0.0], np.cumsum(x * x)])
        self.n = len(x)
        # 雑音の床は録音全体の 3ms ごとの電力の下から 20%。頭は、10ms の窓で（その窓の下から 20% より）QUIET_DB の下に QUIET_S 続いた後、
        # 1ms の窓で床から FIND_DB を越えた時刻。hwcheck.find_onsets（閾値を録音全体の大きさの 99 パーセンタイルの割合で決める）は、速い DR で
        # 一瞬だけ大きい音ばかりの録音で 99 パーセンタイルが雑音とほぼ同じになり、頭を 1 つも見つけなかった。雑音は低い周波数のうなりを含み、
        # 1ms・3ms の窓では床から 10dB 近く上下して静けさが途中で切れたので、静けさは 10ms の窓で見る
        grid = np.arange(0.01, self.n / rate - 0.01, 0.0005)
        level1, level10 = self.db(grid, 0.001), self.db(grid, 0.01)
        quiet_ref = float(np.percentile(level10, 20))
        # 閾値の基準の床は、静かな所（10ms の窓で下から 20% より QUIET_DB 内）の 3ms の窓の中央値。下から 20% をそのまま床にすると、頭の
        # 閾値が 3〜5dB 下がって雑音の突き出しで頭の時刻がぶれ、TOM の照合が 0.5dB から 1.4dB に悪くなった
        level3 = self.db(grid, 0.003)
        calm3 = level3[level10 < quiet_ref + QUIET_DB]
        self.noise = float(np.median(calm3)) if len(calm3) else float(np.percentile(level3, 20))
        quiet = np.concatenate([[0], np.cumsum(level10 < quiet_ref + QUIET_DB)])
        span = int(QUIET_S / 0.0005)
        # 静けさは 6ms 前までの QUIET_S の間で見る（10ms の窓は前後 5ms を含み、頭の直前で音を拾う）。雑音は 10ms の窓でも時々 10dB ほど
        # 突き出す（最初の音の 50ms 前に出て、最初の的を見失い、2 つ目の的と最初の物差しを最初の 2 音と取り違えた）ので、続けてではなく割合で見る
        back = 12
        found = []
        for i in range(back + span, len(grid)):
            calm = (quiet[i - back] - quiet[i - back - span]) / span
            if level1[i] > self.noise + FIND_DB and calm >= QUIET_FRAC and (not found or grid[i] - found[-1] > QUIET_S):
                found.append(float(grid[i]))
        found = np.array(found)
        sched = LEAD + np.concatenate([[0.0], np.cumsum([n[3] + n[4] for n in notes[:-1]])])
        offset = self.anchor(found, sched, notes)
        # 音ごとに、直前 TRACK_N 音のずれの中央値から近い頭を追う（途中で録音のずれが変わっても追える）。中央値にするのは、遅れて
        # 立ち上がる 1 音（遅い AR の候補、書き込みの遅れ）にずれを引きずられないため（直前の 1 音に揃える形では、+224ms の 1 音の後の
        # 21 音を見失った）。見つからない音は None
        self.onsets, self.jumps = [], []
        recent, outliers = [], []
        for s in sched:
            local = offset + (float(np.median(recent[-TRACK_N:])) if recent else 0.0)
            near = found[np.abs(found - (s + local)) < TRACK_S] if len(found) else found
            if not len(near):
                self.onsets.append(None)
                continue
            f = float(near[np.argmin(np.abs(near - (s + local)))])
            dev = (f - s) - offset
            if abs((f - s) - local) > MATCH_S:
                self.jumps.append((float(s), (f - s) - local))
            # 外れたずれは、TRACK_AGREE 音続けて揃ったときだけ採る（AR の小さい候補は並んで遅れて立ち上がり、ずれを引きずった）
            if abs((f - s) - local) <= OUTLIER_S:
                recent.append(dev)
                outliers = []
            else:
                outliers.append(dev)
                if len(outliers) >= TRACK_AGREE and max(outliers) - min(outliers) <= MATCH_S:
                    recent += outliers
                    outliers = []
            t = f + np.arange(-0.01, 0.01, 0.0001)
            above = np.nonzero(self.db(t, 0.001) > self.noise + ONSET_DB)[0]
            self.onsets.append(float(t[above[0]]) if len(above) else f)
        self.missing = sum(o is None for o in self.onsets)
        # 比べる曲線は、音ごとに帯を選んだ高域通過の後の電力で取る（頭の見つけ方と揃え方は上の広帯域のまま）。台の録音の雑音は 3kHz より
        # 下に固まり（各帯 −64〜−67dBFS、3〜10kHz は −72dBFS）、高域通過で的の頭と雑音の比が CYM で約 13dB、SD のブロック 6 で 9dB 伸びた
        self.key = [0] * len(notes)
        self.es, self.noises = {0: self.e}, {0: self.noise}
        if band_of is not None:
            calm = level10 < quiet_ref + QUIET_DB
            cuts = {}
            for i, n in enumerate(notes):
                spec = band_of(n[0], n[1])
                if spec == "auto":
                    if (n[0], n[1]) not in cuts:
                        cuts[(n[0], n[1])] = self.best_cut(x, [j for j, m in enumerate(notes) if m[0] == n[0] and m[1] == n[1]])
                    spec = cuts[(n[0], n[1])]
                self.key[i] = spec
            self.cuts = cuts
            for cut in sorted(set(self.key)):
                if cut in self.es:
                    continue
                y = highpass(x, rate, cut)
                self.es[cut] = np.concatenate([[0.0], np.cumsum(y * y)])
                lv3 = self.db(grid, 0.003, cut)
                self.noises[cut] = float(np.median(lv3[calm])) if calm.any() else float(np.percentile(lv3, 20))

    def best_cut(self, x, idx):
        """音 idx（同じ種類・ブロックの的）の頭 2〜45ms の電力と、最初の音の前の雑音の電力の比が最もよくなる高域通過の切り目"""
        idx = self.valid(idx)
        first = next((o for o in self.onsets if o is not None), None)
        if not idx or first is None or first < 1.3:
            return 0
        n = 2048
        f = np.arange(n // 2 + 1) * self.rate / n

        def spec(t0, t1):
            seg = x[int(t0 * self.rate):int(t1 * self.rate)]
            frames = [seg[k:k + n] * np.hanning(n) for k in range(0, len(seg) - n, n // 2)]
            if not frames:
                frames = [np.pad(seg, (0, n - len(seg))) * np.hanning(n)]
            return np.mean([np.abs(np.fft.rfft(fr)) ** 2 for fr in frames], axis=0)

        noise = spec(first - 1.2, first - 0.2)
        sig = np.maximum(np.mean([spec(self.onsets[i] + 0.002, self.onsets[i] + 0.045) for i in idx], axis=0) - noise, 0.0)
        score = {c: sig[f >= c].sum() / max(noise[f >= c].sum(), 1e-30) for c in CUTS}
        return max(score, key=score.get)

    def db(self, t, win, key=0):
        e = self.es[key] if key else self.e
        half = max(1, int(win * self.rate / 2))
        c = np.clip(np.round(np.asarray(t) * self.rate).astype(int), half, self.n - half)
        return 10 * np.log10((e[c + half] - e[c - half]) / (2 * half) + 1e-20)

    def noise_of(self, idx):
        idx = self.valid(idx)
        return self.noises[self.key[idx[0]]] if idx else self.noise

    def anchor(self, found, sched, notes):
        """予定と録音のずれ。どの段も最初の 2 音は同じ的なので、間隔が予定どおりで山の大きさがそろった最初の 2 つの頭を探し、その 1 つ目を
        最初の音とする。音の間隔が同じなので、1 音ずれた揃え方は両端の音でしか区別できず、見つけた頭の並び全体に合わせる形は、録り始めの
        余計な立ち上がり（最初の音の 0.27 秒前、1 間隔前）や鳴らない候補（AR = 0）で 1 音ずれた"""
        gap = sched[1] - sched[0]
        peak = [float(np.max(self.db(f + np.arange(0.0, 0.03, 0.0005), 0.002))) for f in found]
        if notes[0][0] == "target" and notes[1][0] == "target":
            for j, f in enumerate(found):
                for k in range(j + 1, len(found)):
                    # 間隔は書き込みの遅れ（5〜70ms を見た。2 つ目の的が 34ms 遅れ、物差しの 2 音を的と取り違えた）を許す
                    if abs(found[k] - f - gap) < ANCHOR_S and abs(peak[k] - peak[j]) < ANCHOR_DB:
                        return float(f - sched[0])
        cands = {round(f - s, 3) for f in found[:8] for s in sched[:8]}
        if not cands:
            return 0.0
        return max(cands, key=lambda o: int(np.sum(np.min(np.abs(found[None, :] - (sched[:, None] + o)), axis=1) < MATCH_S)))

    def valid(self, idx):
        return [i for i in idx if self.onsets[i] is not None]

    def curve(self, idx, t, win):
        """音 idx（複数なら電力の平均）の、頭からの時刻 t の dB。頭が見つからない音は除き、1 つも無ければ -200dB の並び"""
        idx = self.valid(idx)
        if not idx:
            return np.full(len(np.atleast_1d(t)), -200.0)
        p = np.mean([10 ** (self.db(self.onsets[i] + t, win, self.key[i]) / 10) for i in idx], axis=0)
        return 10 * np.log10(p + 1e-20)

    def peak(self, i, win):
        t = np.arange(-0.002, 0.03, STEP / 2)
        env = self.db(self.onsets[i] + t, win, self.key[i])
        k = int(np.argmax(env))
        return float(t[k]), float(env[k])

    def from_peak(self, idx, tau, win, at=None):
        """音 idx を 1 音ずつ自分の最大（at を与えればその時刻、頭から）に揃え、電力を平均した dB（揃えた時刻の大きさに対する）と、
        床の深さ（同じ基準）"""
        idx = self.valid(idx)
        if not idx:
            return np.full(len(tau), -200.0), 0.0
        ps, tops = [], []
        for i in idx:
            tp, top = self.peak(i, win)
            t0 = tp if at is None else at
            ps.append(10 ** (self.db(self.onsets[i] + t0 + tau, win, self.key[i]) / 10))
            tops.append(top if at is None else float(self.db(np.array([self.onsets[i] + t0]), win, self.key[i])[0]))
        ref = 10 * math.log10(np.mean([10 ** (v / 10) for v in tops]))
        return 10 * np.log10(np.mean(ps, axis=0) + 1e-20) - ref, self.noise_of(idx) + FLOOR_MARGIN - ref


def highpass(x, rate, cut):
    """線形位相の FIR の高域通過（ハン窓の sinc の低域通過を引く形）。長さは切り目の 4 周期で、遷移の幅はおよそ切り目の半分。
    遅れは打ち消して返す。cut が 0 なら x のまま"""
    if cut <= 0:
        return x
    n = int(4 * rate / cut) | 1
    k = np.arange(n) - (n - 1) // 2
    lp = np.sinc(2 * cut / rate * k) * np.hanning(n)
    lp /= lp.sum()
    h = -lp
    h[(n - 1) // 2] += 1.0
    block = 1 << 16
    size = 1 << int(np.ceil(np.log2(block + n - 1)))
    hf = np.fft.rfft(h, size)
    y = np.zeros(len(x) + n - 1)
    for a in range(0, len(x), block):
        seg = x[a:a + block]
        out = np.fft.irfft(np.fft.rfft(seg, size) * hf, size)[:len(seg) + n - 1]
        y[a:a + len(seg) + n - 1] += out
    return y[(n - 1) // 2:(n - 1) // 2 + len(x)]


def ruler_cut(hz):
    """正弦波（物差し・乱数の正解・TOM）に掛ける切り目。周波数の 0.7 倍以下で最も高い CUTS"""
    return max(c for c in CUTS if c <= 0.7 * hz)


def slope(t, db):
    if len(t) < 5:
        return math.nan
    return float(-np.polyfit(t, db, 1)[0])


def curve_error(a, fa, b, fb):
    """2 本の形の差。両方が床より上の点の差の 2 乗の平均と、片方だけが沈んだ点の罰。床は 2 本のうち高い方に揃える（高域通過の切り目が
    違うと床の高さが違う）"""
    f = max(fa, fb)
    ua, ub = a > f, b > f
    both = ua & ub
    one = ua ^ ub
    mse = float(np.mean((a[both] - b[both]) ** 2)) if both.any() else 0.0
    return mse + OFF_FLOOR * float(one.sum()) / max(1, len(a))


def shape(take, idx, win):
    """的の音（idx）の形。最大の時刻と深さ 0 の基準、減衰の段の傾き s1、段の終わり knee（秒）と深さ knee_db（最大に対する dB、
    負）、その後の傾き s2、床から FLOOR_MARGIN 上に沈む時刻 t_end。fast は減衰の段の傾きが測れないこと"""
    t = np.arange(0.0, SPAN_END, STEP)
    env = take.curve(idx, t, win)
    k = int(np.argmax(env[:int(0.03 / STEP)]))
    top = float(env[k])
    t_peak = float(t[k])
    noise = take.noise_of(idx)
    below = np.nonzero((t > t_peak) & (env < noise + FLOOR_MARGIN))[0]
    t_end = float(t[below[0]]) if len(below) else float(t[-1])
    m = (t >= t_peak + GUARD) & (t < t_end)
    tt, yy = t[m] - (t_peak + GUARD), env[m] - top
    one = np.polyfit(tt, yy, 1) if len(tt) >= 2 else np.array([0.0, 0.0])
    sse1 = float(np.sum((np.polyval(one, tt) - yy) ** 2))
    best = None
    for kk in np.arange(0.004, tt[-1] - 0.004, 0.0005) if len(tt) else []:
        basis = np.stack([np.ones_like(tt), tt, np.maximum(0.0, tt - kk)], axis=1)
        coef, *_ = np.linalg.lstsq(basis, yy, rcond=None)
        sse = float(np.sum((basis @ coef - yy) ** 2))
        if best is None or sse < best[0]:
            best = (sse, kk, coef)
    out = {"t_peak": t_peak, "top": top, "t_end": t_end, "s1": float(-one[0]), "knee": None, "knee_db": None, "s2": None,
           "fast": False, "noise": noise, "cut": take.key[idx[0]] if idx else 0}
    if best is not None:
        sse2, kk, (a, b1, c) = best
        s1, s2 = -b1, -(b1 + c)
        if sse1 > KNEE_FIT * sse2 and abs(s1 - s2) > KNEE_CHANGE * abs(s1):
            out.update(s1=float(s1), s2=float(s2), knee=float(t_peak + GUARD + kk), knee_db=float(a + b1 * kk))
    # 減衰の段が最大から GUARD の内に終わると、折れ線の当てはめには段の後しか入らない（乱数の正解の DR = 11・KSR = 1 で、最初の傾きが 0 と
    # 出た）。最大の直後の深さが FAST_DROP より下なら、段の終わりをそこまで下がった時刻とし、減衰の段の傾きは測れないものとする
    head = (t >= t_peak + GUARD) & (t < t_peak + GUARD + 0.005)
    after = float(np.median(env[head])) - top if head.any() else 0.0
    # 最初の落ち方がその後の傾きの FAST_RATIO 倍より速いときだけ、速い段の終わりと見る。雑音の音（SD・HH）では、頭の小さな揺れ（−3〜−4dB）を
    # 段の終わりと取り、その後も同じ速さで下がり続けた
    drop_rate = -after / (GUARD + 0.0025)
    if out["knee"] is None and after < -FAST_DROP and drop_rate > FAST_RATIO * max(out["s1"], FLAT):
        reach = np.nonzero((t > t_peak) & (env - top <= after + 1.0))[0]
        out.update(knee=float(t[reach[0]]), knee_db=after, s2=out["s1"], fast=True)
    elif out["knee"] is not None and out["knee"] - t_peak - 2 * GUARD < MIN_SPAN:
        out["fast"] = True
    return out


def slope_ratios(take, block, span, win):
    """的の傾きに対する物差しの傾きの比 {音の番号: 比}。span は頭からの秒。物差しごとに、区間を物差しが床より上にある所までで切り、
    的の傾きもその区間で取り直す。的に高域通過を掛けると的の床が下がって区間が延び、床の高い物差し（低いブロックで切り目 0）は区間の途中で
    床に沈んで、床を含めた傾きがたまたま的に近くなった（HH で DR = 12 と出た）"""
    a, b = span
    tt = np.arange(a, b, STEP)
    tgt = [i for i, n in enumerate(take.notes) if n[1] == block and n[0] == "target"]
    tgt_curve = take.curve(tgt, tt, win)
    ref = slope(tt, tgt_curve)
    out = {}
    for i, n in enumerate(take.notes):
        if n[1] == block and n[0] == "ruler":
            c = take.curve([i], tt, win)
            sunk = np.nonzero(c < take.noise_of([i]) + FLOOR_MARGIN)[0]
            m = sunk[0] if len(sunk) else len(tt)
            if m * STEP < MIN_SPAN:
                out[i] = math.nan
                continue
            r = slope(tt[:m], tgt_curve[:m])
            out[i] = slope(tt[:m], c[:m]) / r if r and r > 0 else math.nan
    return ref, out


def pick_ratio(by_block):
    """by_block: {ブロック: {候補: 比}}。全部の使えるブロックで比が 1/MATCH_RATIO〜MATCH_RATIO に入る候補のうち、|log 比| の和が最小のもの。
    候補を振って比が 4 倍より変わらないブロックは使わない"""
    usable = {}
    for block, rs in by_block.items():
        rs = {k: r for k, r in rs.items() if r and r > 0}
        if rs and max(rs.values()) / min(rs.values()) >= 4 and any(abs(math.log(r)) <= math.log(MATCH_RATIO) for r in rs.values()):
            usable[block] = rs
    if not usable:
        return None, []
    keys = set.intersection(*[set(r) for r in usable.values()])
    score = {k: sum(abs(math.log(usable[b][k])) for b in usable) for k in keys}
    if not score:
        return None, sorted(usable)
    best = min(score, key=score.get)
    if not all(abs(math.log(usable[b][best])) <= math.log(MATCH_RATIO) for b in usable):
        return None, sorted(usable)
    return best, sorted(usable)


def pick_error(by_block):
    """by_block: {ブロック: {候補: 誤差}}。全部のブロックの和が最小の候補と、次点"""
    keys = set.intersection(*[set(e) for e in by_block.values()])
    total = {k: sum(by_block[b][k] for b in by_block) for k in keys}
    order = sorted(total, key=total.get)
    return order[0], total[order[0]], (order[1], total[order[1]]) if len(order) > 1 else (None, math.nan)


class Runner:
    def __init__(self, inst, args, log, truth=None):
        self.inst, self.args, self.log, self.truth = inst, args, log, truth

    def band_of(self, kind, block):
        """音の曲線を取る高域通過の切り目。正弦波（物差し、乱数の正解、TOM）は周波数から決め、雑音の音の的はその録音で決める"""
        if kind == "ruler" or self.truth is not None or self.inst not in NOISY:
            return ruler_cut(base_hz(block) * RULER_ML[self.inst])
        return "auto"

    def record(self, notes, stem):
        """録る。--reuse で、同じ VGM の録音が既にあればそれを使う（解析だけをやり直す）"""
        song = make_song(self.inst, notes, self.truth)
        vgm_path, wav_path = Path(str(stem) + ".vgm"), Path(str(stem) + ".wav")
        if getattr(self.args, "reuse", False) and wav_path.exists() and vgm_path.exists() and vgm_path.read_bytes() == song.to_bytes():
            self.log(f"      reuse {wav_path.name}")
        else:
            # 前の録音は消さずに退ける（使い回しで解析し直したとき、前の段の値が変わって録り直し、照合まで通っていた録音を上書きした）
            if wav_path.exists():
                k = 1
                while Path(f"{stem}.old{k}.wav").exists():
                    k += 1
                wav_path.rename(f"{stem}.old{k}.wav")
                if vgm_path.exists():
                    vgm_path.rename(f"{stem}.old{k}.vgm")
            song.save(str(vgm_path))
            cmd = [sys.executable, str(ROOT / "harness" / "vgm2hw.py"), str(vgm_path), "--port", self.args.port,
                   "--record", str(wav_path), "--device", str(self.args.device)]
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
            if r.returncode != 0:
                raise SystemExit(f"vgm2hw failed: {r.stderr[-500:]}")
        take = Take(str(wav_path), notes, self.band_of)
        if take.missing or take.jumps:
            self.log(f"      {wav_path.name}: {take.missing} notes not found; timing jumps "
                     + ", ".join(f"{d * 1000:+.0f} ms at {s:.1f} s" for s, d in take.jumps))
        return take

    @staticmethod
    def stage(blocks, cands, hold=HOLD, refs=STAGE_REFS, gap=GAP):
        notes = []
        for block in blocks:
            notes += [("target", block, {}, hold, gap)] * refs
            notes += [("ruler", block, v, hold, gap) for v in cands]
        return notes

    def shape_errors(self, take, blocks, tau_of, key_of, at=None):
        """ブロックごとに、最大から tau_of(ブロック) 秒の形の、的に対する物差しの誤差 {候補: 誤差}"""
        out = {}
        for block in blocks:
            win = window(self.inst, block)
            tau = tau_of(block)
            tgt = [i for i, n in enumerate(take.notes) if n[1] == block and n[0] == "target"]
            ref, fref = take.from_peak(tgt, tau, win, None if at is None else at(block))
            out[block] = {}
            for i, n in enumerate(take.notes):
                if n[1] == block and n[0] == "ruler":
                    cur, fcur = take.from_peak([i], tau, win, None if at is None else at(block))
                    out[block][key_of(n[2])] = curve_error(ref, fref, cur, fcur)
        return out

    def run(self, stem):
        inst, log = self.inst, self.log
        res = {"blocks": {}}
        take = self.record(self.stage(BLOCKS, [], refs=REF_COUNT), Path(f"{stem}_shape"))
        per_block = {}
        for block in BLOCKS:
            idx = [i for i, n in enumerate(take.notes) if n[1] == block]
            st = shape(take, idx, window(inst, block))
            res["blocks"][block] = st
            kn = (f"knee {st['knee'] * 1000:.1f} ms at {st['knee_db']:.1f} dB, then {st['s2']:.0f} dB/s" if st["knee"] else "no knee")
            log(f"    block {block}: peak {st['t_peak'] * 1000:.1f} ms, first slope {st['s1']:.0f} dB/s{' (fast)' if st['fast'] else ''}, "
                f"{kn}, floor at {st['t_end'] * 1000:.0f} ms")
            per_block[block] = st
        # 段の終わりが雑音の床から HEADROOM より上にないブロックは、SL・EGT・RR を決めるのに使わない。床に近づいて平らになる所を段の
        # 終わりと、床への沈み込みを持続の段の下がりと読み、乱数の正解の SL = 9・EGT = 1 を SL = 7・EGT = 0 と取り、照合も通した
        low = [b for b, st in per_block.items() if st["knee"] and st["top"] + st["knee_db"] - st["noise"] < HEADROOM]
        for b in low:
            log(f"    block {b}: the knee is {per_block[b]['top'] + per_block[b]['knee_db'] - per_block[b]['noise']:.0f} dB above the noise floor; block not used")
            del per_block[b]
        res["low_blocks"] = low
        if not per_block:
            log("    the knee is too close to the noise floor in every block; nothing decided")
            return res
        kneed = {b: st for b, st in per_block.items() if st["knee"]}
        dr = kr = sl = None
        slow = {b: st for b, st in per_block.items() if not st["fast"]}
        if slow:
            dr, kr, sl = self.decay_by_slope(per_block, slow, kneed, stem, res)
        if dr is None and kneed:
            dr, kr, sl = self.decay_by_shape(kneed, stem, res)
        if dr is None:
            return res
        if not kneed:
            # 段の終わりが床より上に見えない。SL は見えた深さより深いとしか言えず、EGT・RR は床の下に隠れる。SL = 15 と決めて進めると、
            # 乱数の正解の SL = 9・EGT = 0・RR = 9 を SL = 15・EGT = 1・RR = 7 と取り、照合も通した（違いが床の下にあるので照合でも見えない）
            depth = min(st["top"] - (st["noise"] + FLOOR_MARGIN) for st in per_block.values())
            res["SL"] = {"best": None, "how": "no knee above the floor", "min": int(depth // 3)}
            log(f"    no knee above the floor: SL >= {int(depth // 3)} (decays {depth:.0f} dB without a knee); SL, EGT and RR not decided")
            ar = self.attack(dr, kr, 15, stem, res)
            values = {"AR": ar, "DR": dr, "SL": None, "RR": None, "EGT": None, "KSR": kr}
            res["values"] = values
            res["check"] = self.check(values, per_block, stem)
            return res
        # AR を RR より先に決める。物差しの AR が的と違うと最大の位置がずれ、速い RR の形の比較が崩れた（乱数の正解の RR = 12・14 を
        # 14・15 と取った）
        ar = self.attack(dr, kr, sl, stem, res)
        egt, rr = self.sustain(per_block, kneed, ar, dr, kr, sl, stem, res)
        if rr is None:
            return res
        values = {"AR": ar, "DR": dr, "SL": sl, "RR": rr, "EGT": egt, "KSR": kr}
        res["values"] = values
        res["check"] = self.check(values, per_block, stem)
        return res

    def decay_by_slope(self, per_block, slow, kneed, stem, res):
        """減衰の段の傾きの比で DR・KSR、その DR で SL"""
        inst, log = self.inst, self.log
        cands = [{"C.DR": d, "C.KR": k} for k in (0, 1) for d in range(16)]
        take = self.record(self.stage(sorted(slow), cands), Path(f"{stem}_DR"))
        by_block, refs = {}, {}
        for block, st in slow.items():
            span = (st["t_peak"] + GUARD, (st["knee"] - GUARD) if st["knee"] else st["t_end"])
            if span[1] - span[0] < MIN_SPAN:
                continue
            refs[block], rs = slope_ratios(take, block, span, window(inst, block))
            by_block[block] = {(take.notes[i][2]["C.DR"], take.notes[i][2]["C.KR"]): r for i, r in rs.items()}
        best, usable = pick_ratio(by_block)
        res["DR"] = {"how": "slope", "best": best, "blocks": usable, "ref": refs,
                     "ratios": {b: {f"{k[0]},{k[1]}": r for k, r in v.items()} for b, v in by_block.items()}}
        log(f"    (DR, KSR) = {best} from the decay slope over blocks {usable}")
        if best is None:
            return None, None, None
        dr, kr = best
        if not kneed:
            return dr, kr, None
        cands = [{"C.DR": dr, "C.KR": kr, "C.SL": s} for s in range(16)]
        take = self.record(self.stage(sorted(kneed), cands), Path(f"{stem}_SL"))
        diffs = {}
        for block, st in kneed.items():
            win = window(inst, block)
            t_at = np.arange(st["knee"] + SL_AFTER, st["knee"] + SL_AFTER + 0.005, STEP)
            for i, n in enumerate(take.notes):
                if n[1] == block and n[0] == "ruler":
                    top = float(np.max(take.curve([i], np.arange(0.0, 0.03, STEP), win)))
                    lvl = float(np.mean(take.curve([i], t_at, win))) - top
                    diffs.setdefault(n[2]["C.SL"], {})[block] = lvl - st["knee_db"]
        score = {s: sum(abs(v) for v in d.values()) for s, d in diffs.items()}
        sl = min(score, key=score.get)
        res["SL"] = {"how": "level", "diffs": diffs, "best": sl}
        log(f"    SL = {sl} (ruler level after the knee minus the target's knee level by block: "
            + ", ".join(f"{b}: {v:+.1f} dB" for b, v in diffs[sl].items()) + ")")
        return dr, kr, sl

    def decay_by_shape(self, kneed, stem, res):
        """DR・KSR・SL を組で振り、最大から段の終わりの SHAPE_AFTER 後までの形で比べる"""
        sl0 = round(-float(np.median([st["knee_db"] for st in kneed.values()])) / 3)
        sls = [s for s in range(sl0 + SL_BAND[0], sl0 + SL_BAND[1] + 1) if 0 <= s <= 15]
        cands = [{"C.DR": d, "C.KR": k, "C.SL": s} for s in sls for k in (0, 1) for d in range(16)]
        take = self.record(self.stage(sorted(kneed), cands), Path(f"{stem}_DRSL"))
        errs = self.shape_errors(take, sorted(kneed), lambda b: np.arange(0.0, kneed[b]["knee"] - kneed[b]["t_peak"] + SHAPE_AFTER, STEP),
                                 lambda v: (v["C.DR"], v["C.KR"], v["C.SL"]))
        best, err, nxt = pick_error(errs)
        res["DR"] = {"how": "shape", "best": best[:2], "error": err, "next": [nxt[0], nxt[1]], "blocks": sorted(kneed)}
        res["SL"] = {"how": "shape", "best": best[2], "range": sls}
        self.log(f"    (DR, KSR, SL) = {best} from the shape after the peak over blocks {sorted(kneed)} "
                 f"(error {err:.2f}, next {nxt[0]} {nxt[1]:.2f})")
        return best

    def sustain(self, per_block, kneed, ar, dr, kr, sl, stem, res):
        inst, log = self.inst, self.log
        sloped = {b: st for b, st in kneed.items() if st["s2"] is not None and st["s2"] >= FLAT}
        base = {"C.AR": ar, "C.DR": dr, "C.KR": kr, "C.SL": sl}
        if sloped:
            egt = 0
            cands = [dict(base, **{"C.EG": 0, "C.RR": r}) for r in range(16)]
            take = self.record(self.stage(sorted(sloped), cands), Path(f"{stem}_RR"))
            spans = {b: (st["knee"] + GUARD, st["t_end"]) for b, st in sloped.items()}
            tau_of = lambda b: np.arange(0.0, sloped[b]["t_end"] - sloped[b]["t_peak"], STEP)  # noqa: E731
            at = None
        else:
            egt = 1
            hold = max((st["knee"] or st["t_peak"]) + REL_AFTER for st in per_block.values())
            cands = [dict(base, **{"C.EG": 1, "C.RR": r}) for r in range(16)]
            blocks = sorted(per_block)
            take = self.record(self.stage(blocks, cands, hold=hold, gap=REL_GAP), Path(f"{stem}_REL"))
            sloped = {b: {} for b in blocks}
            spans = {}
            for block in blocks:
                idx = [i for i, n in enumerate(take.notes) if n[1] == block and n[0] == "target"]
                t = np.arange(hold, hold + REL_GAP - PRE - KILL, STEP)
                env = take.curve(idx, t, window(inst, block))
                below = np.nonzero(env < take.noise_of(idx) + FLOOR_MARGIN)[0]
                spans[block] = (hold + GUARD, float(t[below[0]]) if len(below) else float(t[-1]))
            tau_of = lambda b: np.arange(0.0, spans[b][1] - hold, STEP)  # noqa: E731
            at = lambda b: hold  # noqa: E731
        by_block = {}
        for block, span in spans.items():
            if span[1] - span[0] >= MIN_SPAN:
                _, rs = slope_ratios(take, block, span, window(inst, block))
                by_block[block] = {take.notes[i][2]["C.RR"]: r for i, r in rs.items()}
        rr, usable = pick_ratio(by_block)
        how = "slope"
        tie = None
        if rr is None:
            errs = self.shape_errors(take, sorted(sloped), tau_of, lambda v: v["C.RR"], at)
            rr, err, nxt = pick_error(errs)
            how = f"shape (error {err:.2f}, next RR {nxt[0]} {nxt[1]:.2f})"
            usable = sorted(sloped)
            if nxt[0] is not None and nxt[1] < TIE * max(err, TIE_FLOOR):
                tie = [rr, nxt[0]]
        res["RR"] = {"egt": egt, "best": rr, "how": how, "blocks": usable, "tie": tie,
                     "ratios": {b: {str(k): r for k, r in v.items()} for b, v in by_block.items()}}
        log(f"    EGT = {egt} ({'decays' if egt == 0 else 'flat'} after the knee), RR = {rr} by {how} over blocks {usable}")
        return egt, rr

    def attack(self, dr, kr, sl, stem, res):
        inst = self.inst
        cands = [{"C.DR": dr, "C.KR": kr, "C.SL": sl, "C.EG": 1, "C.RR": 7, "C.AR": a} for a in range(16)]
        take = self.record(self.stage(AR_BLOCKS, cands), Path(f"{stem}_AR"))
        scores = {}
        for block in AR_BLOCKS:
            win = window(inst, block) / 2
            tgts = [rise(take, [i], win) for i, n in enumerate(take.notes) if n[1] == block and n[0] == "target"]
            for i, n in enumerate(take.notes):
                if n[1] == block and n[0] == "ruler":
                    t_r, rise_r = rise(take, [i], win)
                    err = 0.0
                    for t_t, rise_t in tgts:
                        m = min(len(rise_t), len(rise_r))
                        err += (float(np.mean((rise_t[:m] - rise_r[:m]) ** 2)) if m else 100.0) + (1000 * (t_t - t_r)) ** 2
                    scores.setdefault(n[2]["C.AR"], {})[block] = err / len(tgts)
        total = {a: sum(v.values()) for a, v in scores.items()}
        order = sorted(total, key=total.get)
        # 次点が近ければ決まらない。KSR = 1 だと、測ったブロックでは AR の 13〜15 が同じ速さに頭打ちになりうる（乱数の正解の AR = 15 を
        # 14 と、14 を 13 と取り、どちらも次点と同点だった）
        tie = [order[0], order[1]] if total[order[1]] < TIE * max(total[order[0]], TIE_FLOOR) else None
        res["AR"] = {"scores": scores, "best": order[0], "tie": tie}
        self.log(f"    AR = {order[0]} (score {total[order[0]]:.2f}, next AR {order[1]} {total[order[1]]:.2f})"
                 + (" -> tie, not decided" if tie else ""))
        return order[0]

    def check(self, values, per_block, stem):
        """決めた値の物差しと的を、最大からの形で比べる。HOLD 秒鳴らす音と、頭から CHECK_OFF 秒で離す音（減衰の途中からの解放。EGT の
        取り違えは解放の速さに出る）の 2 通り。段の終わりが見えず SL・EGT・RR が決まっていないときは、物差しを SL = 15・EGT = 1 にして、
        離さない音だけで比べる（DR・KSR・AR の確かめ）"""
        partial = values["SL"] is None
        fill = {"SL": 15, "EGT": 1, "RR": 7}
        patch = {name: (values[key] if values[key] is not None else fill[key]) for key, name in NAMES}
        # HH・TOM（リズムモードでモジュレータの位置の演算子）は、離すと EGT によらず RR で解放する（旋律のキャリアは EGT = 0 なら
        # RR = 7 相当）。離す音の物差しは EGT = 1 にして RR で解放させる。CHECK_OFF は段の終わりより前なので、離す前の形は EGT によらない
        # 乱数の正解（旋律のユーザー音色）を的にするときは、的もキャリアなので当てはまらない
        off_patch = dict(patch, **{"C.EG": 1}) if self.inst in MOD_SLOT and self.truth is None else patch
        kinds = (("hold", HOLD, patch),) if partial else (("hold", HOLD, patch), ("off", CHECK_OFF, off_patch))
        notes = []
        for block in BLOCKS:
            for _, hold, p in kinds:
                notes += [("target", block, {}, hold, REL_GAP)] * CHECK_COUNT + [("ruler", block, p, hold, REL_GAP)] * CHECK_COUNT
        take = self.record(notes, Path(f"{stem}_check"))
        out = {}
        tau = np.arange(0.0, SPAN_END, STEP)
        for block in BLOCKS:
            win = window(self.inst, block)
            rms = {}
            for label, hold, _ in kinds:
                tgt = [i for i, n in enumerate(notes) if n[1] == block and n[3] == hold and n[0] == "target"]
                rul = [i for i, n in enumerate(notes) if n[1] == block and n[3] == hold and n[0] == "ruler"]
                # 1 音ずつ、頭に揃えて（AR も揃えたので頭の位置は同じになる）、自分の最大に対する dB で比べ、組の中央値を取る。書き込みが
                # 遅れた 1 音で照合が崩れないように
                tgt, rul = take.valid(tgt), take.valid(rul)
                curves = {}
                for i in tgt + rul:
                    c = take.db(take.onsets[i] + tau, win, take.key[i])
                    top = float(np.max(c[:int(0.03 / STEP)]))
                    curves[i] = (c - top, take.noise_of([i]) + FLOOR_MARGIN - top)
                pair = []
                for i in tgt:
                    for j in rul:
                        (a, fa), (b, fb) = curves[i], curves[j]
                        # どちらかが床より上の点で比べ、沈んだ側は床の値で数え、差の絶対値の 75% 点を取る。両方が床より上の点だけで
                        # 比べると、片方だけが先に沈む違い（離した後の速さの違い）を数えず、EGT と RR を取り違えた物差しを通した。
                        # 2 乗平均では、床の近くの雑音の跳ね（1〜3ms の窓で 10dB ほど、点は少ない）を拾って本物の TOM を落とした
                        # 床は 2 本のうち高い方に揃える。的と物差しで高域通過の切り目が違うと床の高さも違い、それぞれの床で数えると
                        # 床の差がそのまま差に入った（CYM の離す音で、物差しは −30〜−40dB、的は −48〜−55dB で止まり、7〜12dB 外れた）
                        f = max(fa, fb)
                        either = (a > f) | (b > f)
                        if either.sum() >= 4:
                            d = np.maximum(a, f)[either] - np.maximum(b, f)[either]
                            pair.append(float(np.percentile(np.abs(d), 75)))
                rms[label] = float(np.median(pair)) if pair else math.nan
            out[block] = rms
        # 数字の出ないブロック（音が見つからない）があれば通さない。出たブロックだけで通すと、比べていない所を通したことになる
        vals = [v for r in out.values() for v in r.values()]
        worst = math.nan if any(math.isnan(v) for v in vals) else max(vals)
        ok = not math.isnan(worst) and worst <= CHECK_DB
        self.log("    check (75th percentile of |diff| dB, " + ("held only" if partial else "held / released at %d ms" % round(CHECK_OFF * 1000))
                 + "): " + ", ".join(f"block {b}: " + " / ".join(f"{v:.2f}" for v in r.values()) for b, r in out.items())
                 + f" -> {'ok' if ok else 'NOT ok'}")
        return {"blocks": out, "worst": worst, "ok": ok}


def rise(take, idx, win):
    """最大より ALIGN_DB 下を越えた時刻から、最大までの dB（最大に対する）の列と、最大までの秒"""
    t = np.arange(-0.005, 0.03, STEP / 2)
    env = take.curve(idx, t, win)
    k = int(np.argmax(env))
    top = env[k]
    above = np.nonzero(env[:k + 1] >= top - ALIGN_DB)[0]
    j = int(above[0]) if len(above) else k
    return float(t[k] - t[j]), env[j:k + 1] - top


def truth_patch(seed, k, inst):
    """道具の確かめに使う乱数の的（k は 1 から）。物差しと同じ形（モジュレータは鳴らさない）で、キャリアのエンベロープだけを乱数にする。
    リズムの音に似せて、アタックは速く（AR 11〜15）、減衰の段が見える速さ（DR 5〜12）にする"""
    rng = random.Random(f"rhythmfit-{seed}-{k}")
    return ruler(inst, {"C.AR": rng.randrange(11, 16), "C.DR": rng.randrange(5, 13), "C.SL": rng.randrange(1, 11),
                        "C.EG": rng.randrange(2), "C.RR": rng.randrange(16), "C.KR": rng.randrange(2)})


def decided(takes):
    """値ごとに、全部の通しが check を通り、同じ値で、同点でなければその値、そうでなければ None"""
    out = {}
    ok = all(t.get("values") and t.get("check", {}).get("ok") for t in takes)
    for key, _ in NAMES:
        vals = [(t.get("values") or {}).get(key) for t in takes]
        tied = any((t.get(key) or {}).get("tie") for t in takes)
        out[key] = vals[0] if ok and not tied and vals[0] is not None and all(v == vals[0] for v in vals) else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="リズムの HH・SD・TOM・CYM のエンベロープを、物差しのユーザー音色と比べて決める")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rn = sub.add_parser("run")
    rn.add_argument("--inst", required=True, choices=sorted(INST))
    rn.add_argument("--port", required=True)
    rn.add_argument("--device", required=True)
    rn.add_argument("--takes", type=int, default=2)
    rn.add_argument("--truth-seed", help="道具の確かめ。的をリズムの音の代わりに、この種の乱数のユーザー音色にする")
    rn.add_argument("--truths", default="1", help="--truth-seed の番号の並び")
    rn.add_argument("--reuse", action="store_true", help="同じ VGM の録音が既にあれば、録らずにそれを使う")
    rn.add_argument("--out-dir", default=str(ROOT / "out" / "hw" / "rhythmfit"))
    rn.add_argument("--json")
    sm = sub.add_parser("summarize")
    sm.add_argument("json", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "summarize":
        for p in args.json:
            for r in json.loads(Path(p).read_text(encoding="utf-8")):
                d = decided(r["takes"])
                tv = r.get("truth_values")
                cells = []
                for key, _ in NAMES:
                    takes = [(t.get("values") or {}).get(key) for t in r["takes"]]
                    cell = f"{key} {d[key]}" if d[key] is not None else f"{key} ({'/'.join(str(v) for v in takes)})"
                    if tv:
                        cell += "" if d[key] is None else (" ok" if d[key] == tv[key] else f" WRONG({tv[key]})")
                    cells.append(cell)
                checks = "/".join("ok" if t.get("check", {}).get("ok") else "NG" for t in r["takes"])
                print(f"{r['inst']:4} " + ", ".join(cells) + f"  check {checks}" + (f"  truth {tv}" if tv else ""))
        return 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    def log(s):
        print(s, flush=True)

    jobs = [None] if not args.truth_seed else [int(v) for v in args.truths.split(",")]
    for k in jobs:
        truth = truth_patch(args.truth_seed, k, args.inst) if k else None
        tv = {key: truth[name] for key, name in NAMES} if truth else None
        log(f"{args.inst}" + (f" truth {k}: {tv}" if tv else ""))
        takes = []
        for n in range(args.takes):
            log(f"  take {n + 1}")
            name = f"{args.inst}" + (f"_truth{args.truth_seed}-{k}" if k else "") + f"_t{n + 1}"
            takes.append(Runner(args.inst, args, log, truth).run(out_dir / name))
        results.append({"inst": args.inst, "truth_values": tv, "takes": takes})
        if args.json:
            Path(args.json).write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
