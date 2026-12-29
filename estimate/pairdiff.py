"""内蔵音色と、今の値のユーザー音色を、実チップで 1 対ずつ鳴らして引き、残った差から、本当の値を探す。

    py estimate/pairdiff.py record --values V.json --patch K[,K...] --port P --device N --out REC.wav [--length S|L] [--pairs 10] [--blocks 0,...,7] [--null] [--first K@S]
    py estimate/pairdiff.py now    --values V.json --patch K[,K...] --rec REC.wav [REC2.wav ...]
    py estimate/pairdiff.py table  --values V.json --patch K --rec ... [--at FIELD=V,...] [--grid "FIELD=RANGE ..."]
    py estimate/pairdiff.py solve  --values V.json --patch K[,K...] --rec ... [--out DIR]
    py estimate/pairdiff.py ties   --values V.json --patch K[,K...] --rec S1.wav [S2.wav ...] [LONG.wav ...] --out DIR
    py estimate/pairdiff.py apply  --values V.json --patch K[,K...] --out DIR
    py estimate/pairdiff.py env    --patch K[,K...] --rec REC.wav [REC2.wav ...] [--null-rec NULL.wav ...] [--out RESULT.json]
    py estimate/pairdiff.py limit  --values V.json --patch K[,K...] --rec NULL_S.wav NULL_L.wav ... --out SAMPLES.json
    py estimate/pairdiff.py limit  --from SAMPLES_A.json [SAMPLES_B.json ...]

env と limit は pairenv.py にある（説明もそこ）。env は、短い時間の窓ごとの大きさの比でエンベロープの違いを探す。limit は、OVER_DB を内蔵音色どうしの録音から決める。

apply は、ties（模型どうしの chip には samesound.py exact）の結果を values に書く。値は 8 バイトが最も小さいもの。"ties" には、同じ組の中で、音で区別できない組の規則で
最も小さい値に移らない違いのある欄の名前を [[[欄, …], [[最小の値, …], [録音に最も近い値, …]]]] の形で残す（README の「同じに聞こえる値の中で最小」に出る）。
ただし DR・SL・EGT・RR は、見つけた値が、鳴らし通した音で今の値と同じなら、今の値を残す（鳴らし通した音では効かない欄の値は、hiddeneg.py で決めたもの）。

内蔵音色とユーザー音色を別々に模型と比べると、RE1 の台で乗る小さな段差（模型に無い。step_shape）や経路の癖が残り、静かな頭にだけ出る欄（キャリアが立ち上がる前に終わる
モジュレータの AR・DR など）が見えない。同じチップの 2 音を引けば、どちらも消える。対の 2 音は、エンベロープの刻みの同じ所（EG_TICK の整数倍の間隔）で鳴らし、
対ごとに刻みの中の位置をばらす。差が雑音を OVER_DB より越える所（高さ × 区間）が 1 つも無ければ、今の値は内蔵音色と同じ音とする（now）。
差が残るときは、値を替えたときに模型が出す差と比べる。候補の点は 2 つ。どちらも高さ × 区間で平均する。
- X: (録音の差 − 模型の差) の電力 ÷ 差の平均の雑音の電力（対数の平均。合う候補で 0 ほど）。音ごとに形の変わる雑音（強い帰還の頭）があると、合う候補でも大きくなる
- D: 内蔵音色の 1 音ごとに、段差と経路の癖（ユーザー音色の平均 − 模型の今の値の平均）を引き、刻みの中の位置を変えた描画のうち最も近いものとの差（dB）
solve は、外れの大きい高さで、モジュレータとキャリアの欄の組（STEPS）を順に振り、D と X を合わせた点（SCORE）の最も小さい値へ移ることを、動かなくなるまで繰り返す。
ties は、差の消えた値のまわりで、録音と矛盾しない値を全部出し、そのうち 8 バイトが最も小さいものを選ぶ。短い音と長い音の録音を両方渡す。
矛盾は、share の β が 1 から SIGMA 倍の誤差（と SLOP）より離れていること。小さい値に移ったら、そこからまた探す。
--null は、対の 2 音とも内蔵音色にする（誤検出の率を測る対照。読む側は、2 音目をユーザー音色の位置として同じに数える）。
--first 13@0.06 は、対の 2 音とも内蔵音色 13 で鳴らし始め、0.06 秒後に、的の内蔵音色と、その値のユーザー音色に替える（どちらも 30h の書き込み 1 回）。音の途中で替えたときの音まで同じかを見る。
区間は替えた時から数える。読むのは env と specdiff.py だけ（ほかは模型のキーオンの音と比べるので使えない）。
見つけた値は、その値のユーザー音色で対を録り直して、now で差が消えることを確かめてから使う。模型に描かせるのはユーザー音色だけ。
"""
import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for d in (HERE, ROOT / "analysis", ROOT / "harness"):
    sys.path.insert(0, str(d))
import headhit as hh  # noqa: E402
import modelhead as mh  # noqa: E402
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import regimage as ri  # noqa: E402
import samesound as ss  # noqa: E402
import voicefit as vf  # noqa: E402
import pairenv as pe  # noqa: E402  （pairenv も pairdiff を読む。どちらも相手を関数の中でだけ使うので、読む順によらず動く）

LIMIT = 480.0                        # ties の 1 音色の秒数の上限
SIGMA, SLOP = 3.5, 0.35              # ties で、β が 1 - (SIGMA × 誤差と SLOP の大きい方) より小さい値を外れとする
FAR_DB, HIDDEN_DB = -16.0, -50.0     # ties で、模型の差（混ぜた 8 つの高さ。山の区間に対する dB）がこれより大きい値は外れ、小さい値はこの長さでは見えないとする
# now で「差が残る」とする、差が雑音（NOISE_FLOOR より小さければ NOISE_FLOOR）を越える量（dB）。内蔵音色どうしの対（record --null）で、短い音か長い音の
# どこか 1 か所でも偶然に越える音色が、3 チップのどれでも 5% 以下になる組のうち、2 つの線の和が最も小さいもの（limit が選ぶ。最も悪いチップで 4.7%、全体で 3.6%）。
# 短い音 10 対・ブロック 0〜7、長い音 4 対・ブロック 1・3・5・7 で決めたもので、対や高さの数を変えたら決め直す
OVER_DB = {"S": 10.0, "L": 7.5}
NOISE_FLOOR = -35.0
FLOOR_DB = -35.0                     # D で、山の区間よりこれ以上小さい区間は、山のこの下の電力で割る
SEARCH = 288                         # 標本（±6ms）
OUTLIER = 8.0                        # 対の差が、対の中央値からこの倍数を超えて離れた対は、揃え損ないとして外す
PLACES = 5                           # 模型の差を平均する、刻みの中の位置の数
KILL_ON, KILL_OFF, SETUP, KEY = 0.003, 0.020, 0.030, 0.050      # 1 音の枠の頭から（秒）
# 長さ: (枠が EG_TICK の何倍か, 押す長さ, 区間の境目（秒）)
TAKES = {"S": (1, 0.18, (0, 0.002, 0.006, 0.02, 0.06, 0.18, 0.20, 0.24)), "L": (6, 1.6, (0, 0.1, 0.4, 0.8, 1.2, 1.6, 1.65, 1.8))}
PRE = ss.PRE
MARKS = 8
MARK = dict({n: 0 for n in op.FIELDS}, **{"M.TL": 63, "C.ML": 1, "C.AR": 15, "C.EG": 1, "C.RR": 15})


def song(values, patches, blocks, pairs, length, null=False, first=None):
    """(曲, [(番号, 高さ, 内蔵音色の位置か, 対の番号, 予定のキーオン)])。null なら、ユーザー音色の位置の音も内蔵音色で鳴らす。first は (始めの内蔵音色, 替えるまでの秒数) で、付けると予定のキーオンの代わりに替える時刻を返す"""
    ticks, hold, edges = TAKES[length]
    before, lead = first or (None, 0.0)
    ticks += int(np.ceil(lead * mf.RATE / vf.EG_TICK))
    lo, hi = mf.FNUM & 0xFF, mf.FNUM >> 8
    kill = op.encode(vf.KILL)
    rng = np.random.default_rng(11)
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00)]
    plan = []
    t = mf.HW_LEAD
    # 録音の遅れを測る目印。立ち上がりの遅い音色ばかりの曲では、音色を書くときの小さな雑音をキーオンと取り違える
    for _ in range(MARKS):
        at = lambda s: round((t + s) * mf.R)     # noqa: E731,B023
        ev += [(at(0), r, v) for r, v in enumerate(op.encode(MARK))] + [(at(0), 0x10, lo), (at(0), 0x20, (7 << 1) | hi), (at(0), 0x30, 0x00)]
        ev += [(at(KEY), 0x20, 0x10 | (7 << 1) | hi), (at(KEY + 0.03), 0x20, (7 << 1) | hi)]
        plan.append((0, 7, False, 0, at(KEY) / mf.R))
        t += 0.15
    # 頭の形が音ごとに入れ替わる音色があり、全部の対が同じ順だと、順の違いが音色の違いに見える。どちらを先に鳴らすかは半分ずつにする
    order = {(k, b): rng.permutation([True] * ((pairs + 1) // 2) + [False] * (pairs // 2)) for k in patches for b in blocks}
    for i in range(pairs):
        for k in patches:
            regs = op.encode(ri.image(values[str(k)])[0])
            for b in blocks:
                for rom in ((True, False) if order[k, b][i] else (False, True)):
                    at = lambda s: round((t + s) * mf.R)     # noqa: E731,B023
                    ev += [(at(0), 0x30, 0x0F)] + [(at(0), r, v) for r, v in enumerate(kill)] + [(at(0), 0x10, lo), (at(0), 0x20, (7 << 1) | hi)]
                    ev += [(at(KILL_ON), 0x20, 0x10 | (7 << 1) | hi), (at(KILL_OFF), 0x20, (7 << 1) | hi)]
                    # 内蔵音色の音でも、ユーザー音色のレジスタに同じ値を書き、書き込みの並びを揃える
                    ev += [(at(SETUP), r, v) for r, v in enumerate(regs)] + [(at(SETUP), 0x20, (b << 1) | hi), (at(SETUP), 0x30, before << 4 if first else k << 4 if rom or null else 0x00)]
                    ev += [(at(KEY), 0x20, 0x10 | (b << 1) | hi)] + ([(at(KEY + lead), 0x30, k << 4 if rom or null else 0x00)] if first else [])
                    ev += [(at(KEY + lead + hold), 0x20, (b << 1) | hi)]
                    plan.append((k, b, rom, i, at(KEY + lead) / mf.R))
                    t += ticks * vf.EG_TICK / mf.RATE
                t += rng.random() * vf.EG_TICK / mf.RATE
    return mf.write_events(ev + [(round((t + 0.1) * mf.R), 0x0F, 0x00)], t + 0.2), plan


def template(args):
    """候補ごとの、模型の波形（PLACES 通りの位置の平均）。(候補 × 標本)。PRE 秒前から"""
    voices, block, length = args
    ss.LENGTHS["pair"] = TAKES[length]
    y = ss.render_at(voices, block, "pair", PLACES, seed=block)
    return y


STEP_MOST = 0.004                    # 内蔵とユーザーで違ってよい、キーオンの直流の段差（録音の振幅。ふつうの音の山は 0.09）


def step_shape(n):
    """RE1 の台でキーオンに入る段差の形（標本 n 個）。45 音色 × 8 つの高さの差の中央値で、3 チップとも大きさ 0.0019・時定数 8.5ms だった"""
    t = np.arange(n) / mh.RATE - PRE
    return np.where(t >= 0, np.exp(-np.maximum(t, 0) / 0.0085), 0.0)


def without_step(z):
    """最後の軸が時間の差 z から、段差 1 つ分（頭の 20ms に最も合う大きさ。0〜STEP_MOST）を引く。RE1 の台で録ると、内蔵音色の音に、音色の値と
    関係なく、キーオンで小さな段差がユーザー音色より余分に乗る。チップの性質ではない（SPFM Light の台と MSE では出ない。出ない台では引く大きさが 0 に近い）"""
    h = step_shape(z.shape[-1])
    a, b = int(PRE * mh.RATE), int((PRE + 0.02) * mh.RATE)
    g = np.clip((z[..., a:b] * h[a:b]).sum(axis=-1) / (h[a:b] ** 2).sum(), 0.0, STEP_MOST)
    return z - g[..., None] * h


def without_step_free(z):
    """without_step と同じ形を、大きさと符号を問わずに引く（模型の差から、段差と見分けのつかない成分を除くため）"""
    h = step_shape(z.shape[-1])
    a, b = int(PRE * mh.RATE), int((PRE + 0.02) * mh.RATE)
    return z - ((z[..., a:b] * h[a:b]).sum(axis=-1) / (h[a:b] ** 2).sum())[..., None] * h


def aligned(q, ref, win, nfft, F):
    """q を ref に、重み win の相互相関で端数まで揃える（±SEARCH 標本。録音の書き込みは音ごとに 4ms ほど揺れる）"""
    n = len(ref)
    c = np.fft.irfft(np.fft.rfft(q, nfft) * np.conj(F), nfft)
    near = np.concatenate([np.arange(0, SEARCH + 1), np.arange(-SEARCH, 0)])
    k = int(near[int(np.argmax(c[near]))])
    a, b, d = c[(k - 1) % nfft], c[k % nfft], c[(k + 1) % nfft]
    k = k + 0.5 * (a - d) / (a - 2 * b + d + 1e-30)
    return np.fft.irfft(np.fft.rfft(q, nfft) * np.exp(2j * np.pi * np.fft.rfftfreq(nfft) * k), nfft)[:n]


MULTS = (0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 12, 12, 15, 15)
ENV_GAIN = 1e-3                      # エンベロープの重なりがこれより良くならなければ、周期を替えない（平らな音では周期を選べない）


def shift(x, s):
    """最後の軸を s 標本（端数つき）遅らせる"""
    n = x.shape[-1]
    nfft = 1 << int(np.ceil(np.log2(n + abs(s) + 2)))
    return np.fft.irfft(np.fft.rfft(x, nfft) * np.exp(-2j * np.pi * np.fft.rfftfreq(nfft) * s), nfft)[..., :n]


def register(rec, model, period, win):
    """録音の平均 rec が、模型 model より何標本遅れているか。波形の相関は 1 周期ずれた所でも高く、同じ波形が続く音では周期を取り違える。
    波形で半周期の中を詰め、その候補を周期ずつずらしたものの中から、エンベロープ（1ms の実効値）が最もよく重なるものを選ぶ"""
    nfft = 1 << int(np.ceil(np.log2(2 * len(rec))))
    c = np.fft.irfft(np.fft.rfft(rec * win, nfft) * np.conj(np.fft.rfft(model * win, nfft)), nfft)
    half = max(1, int(period / 2))
    near = np.concatenate([np.arange(0, half + 1), np.arange(-half, 0)])
    k = int(near[int(np.argmax(c[near]))])
    a, b, d = c[(k - 1) % nfft], c[k % nfft], c[(k + 1) % nfft]
    fine = k + 0.5 * (a - d) / (a - 2 * b + d + 1e-30)
    w = max(1, int(0.001 * mh.RATE))

    def env(x):
        return np.sqrt(np.convolve(x ** 2, np.ones(w) / w, mode="same")) * win
    er = env(rec)

    def overlap(s):
        em = env(shift(model, s))
        return float(np.dot(er, em) / (np.linalg.norm(er) * np.linalg.norm(em) + 1e-30))
    cands = [fine + j * period for j in range(-int(SEARCH / period) - 1, int(SEARCH / period) + 2) if abs(fine + j * period) <= SEARCH]
    scores = {q: overlap(q) for q in cands}
    top = max(scores, key=scores.get)
    return top if scores[top] > scores[fine] + ENV_GAIN else fine


def load(rec, length, plan, lead=0.0):
    """{(番号, 高さ): [(内蔵, ユーザー)]}。lead は、plan の時刻がキーオンより何秒後か（record --first）"""
    wav = Path(rec)
    late = wav.with_suffix(".late.json")
    hold = TAKES[length][1]
    if late.exists():
        bad = np.array([t for t, ms in json.loads(late.read_text(encoding="utf-8")) if ms > vf.LATE_KEY] or [-1.0])
        lost = {tuple(p[:2]) + (p[3],) for p in plan if p[0] and min(np.abs(bad - p[4] - at).min() for at in (-lead, 0.0, hold)) < 1e-3}
        plan = [p for p in plan if tuple(p[:2]) + (p[3],) not in lost]
    x = mh.read_chip(wav)
    total = np.concatenate([[0.0], np.cumsum(vf.highpass(x, mh.RATE) ** 2)])
    marks = [p[4] for p in plan if not p[0]]
    T = np.array(marks or [p[4] for p in plan])
    plan = [p for p in plan if p[0]]

    def g(q):
        return total[((T + q) * mh.RATE).astype(int)]

    def rise(q):
        return np.log(g(q + 0.003) - g(q) + 1e-9) - np.log(g(q) - g(q - 0.003) + 1e-9)
    port = wav.with_suffix(".port")
    if marks and port.exists() and port.read_text(encoding="utf-8").upper().startswith("MSXGCA"):
        # MGA は、頭のずれが録音ごとに 0.55〜0.69 秒と変わる。広く探すと目印 1 つ分ずれた所にも合うので、目印の全部が立ち上がる所を採る
        s = max(np.arange(0.45, 0.85, 0.0005), key=lambda q: rise(q).min())
    else:
        s = max(mf.shift_range(wav) if marks else np.arange(0.674, 0.700, 0.00025), key=lambda q: np.median(rise(q)))
    n = int((PRE + TAKES[length][2][-1]) * mh.RATE) + SEARCH          # 遅れた音の終わりも切れないように
    out = {}
    for k, b, rom, i, t in plan:
        a = int(round((t + s - PRE) * mh.RATE))
        q = x[a:a + n]
        out.setdefault((k, b), {}).setdefault(i, {})[bool(rom)] = q - q[:int(PRE * mh.RATE * 0.5)].mean()
    return {key: [(v[True], v[False]) for v in p.values() if len(v) == 2] for key, p in out.items()}


class Patch:
    """1 つの音色の録音を、揃えて、差と段差にしておく"""

    def __init__(self, base, k, takes, length, gain, workers, blocks=None):
        self.base, self.length, self.gain, self.workers = base, length, gain, workers
        self.blocks = [b for b in sorted(b for kk, b in takes if kk == k) if blocks is None or b in blocks]
        self.edges = [int((PRE + e) * mh.RATE) for e in TAKES[length][2]]
        with ProcessPoolExecutor(workers) as pool:
            drawn = list(pool.map(template, [([base], b, length) for b in self.blocks]))
        self.data, self.own, self.pairs, self.lag = {}, {}, {}, {}
        self.now = np.zeros((len(self.blocks), len(self.edges) - 1, 2))
        for j, b in enumerate(self.blocks):
            own = drawn[j][0].mean(axis=0) * gain
            pairs = takes[k, b]
            n = min([len(own)] + [len(q) for q, _ in pairs])
            own = own[:n]
            win = np.zeros(n)
            z = int((PRE + TAKES[length][1]) * mh.RATE)
            # 立ち上がりを含めると、速い音色で周期を 1 つ取り違えない
            a = int((PRE + 0.0005) * mh.RATE)
            win[a:z] = 1
            e = int(0.02 * mh.RATE)
            win[z - e:z] = np.linspace(1, 0, e)
            nfft = 1 << int(np.ceil(np.log2(2 * n + 2 * SEARCH)))
            F = np.fft.rfft(own * win, nfft)
            # 対の片方ずつを模型の波形に揃え、次に、揃えたユーザー音色の平均に揃え直す（模型との小さな違いで揃え方が偏らないように）
            for _ in range(2):
                al = [(aligned(q, own, win, nfft, F), aligned(r, own, win, nfft, F)) for q, r in pairs]
                mean = np.mean([r for _, r in al], axis=0)
                F = np.fft.rfft(mean * win, nfft)
            d = np.array([q - r for q, r in al])
            far = ((d - np.median(d, axis=0)) ** 2).mean(axis=1)
            keep = far <= OUTLIER * np.median(far)
            d = d[keep]
            m, var = d.mean(axis=0), d.var(axis=0, ddof=1) / len(d)
            bare = without_step(m)
            segs = list(zip(self.edges, self.edges[1:]))
            power = np.array([np.mean(mean[q:r] ** 2) for q, r in segs])
            noise = np.array([var[q:r].mean() for q, r in segs])
            rom = np.array([q for (q, _), ok in zip(al, keep) if ok]) - (mean - own)
            self.data[b] = (m, noise, power, rom, n, len(d))
            # 模型との比べ（score・share）は、模型の側をこの分だけ遅らせる。録音の側は動かさない（now の数を変えない）
            period = mh.RATE / (mf.FNUM * mf.RATE / 2 ** (19 - b) * max(MULTS[base["C.ML"]], MULTS[base["M.ML"]]))
            self.lag[b] = register(mean, own, period, win)
            self.own[b], self.pairs[b] = shift(own, self.lag[b]), d
            self.now[j] = np.array([[10 * np.log10(np.mean(bare[q:r] ** 2) / power.max()), 10 * np.log10(v / power.max())] for (q, r), v in zip(segs, noise)])

    def worst_blocks(self, count):
        """差が雑音より大きい順の高さ"""
        over = (np.maximum(self.now[:, :, 0], -40) - np.maximum(self.now[:, :, 1], -40)).clip(0).sum(axis=1)
        return [self.blocks[j] for j in np.argsort(-over)[:count]]

    def score(self, moves, blocks=None, pool=None):
        """moves（base から替えた欄）ごとの (X の対数の平均, D, X の最大)"""
        blocks = blocks or self.blocks
        voices = [dict(self.base, **m) for m in moves]
        size = 20
        jobs = [(voices[i:i + size], b, self.length) for b in blocks for i in range(0, len(voices), size)]
        if pool:
            drawn = list(pool.map(template, jobs))
        else:
            with ProcessPoolExecutor(self.workers) as own:
                drawn = list(own.map(template, jobs))
        per = -(-len(voices) // size)
        X = np.zeros((len(voices), len(blocks), len(self.edges) - 1))
        D = np.zeros_like(X)
        for j, b in enumerate(blocks):
            m, noise, power, rom, n, _ = self.data[b]
            each = shift(np.concatenate(drawn[j * per:(j + 1) * per])[:, :, :n] * self.gain, self.lag[b])
            rest = without_step(m[None] - (each.mean(axis=1) - self.own[b][None]))
            for s, (p, q) in enumerate(zip(self.edges, self.edges[1:])):
                X[:, j, s] = np.mean(rest[:, p:q] ** 2, axis=1) / noise[s]
            e = np.zeros((len(voices), len(self.edges) - 1))
            for r in rom:
                z = without_step(each - r[None, None])
                e += np.array([np.mean(z[:, :, p:q] ** 2, axis=2).min(axis=1) for p, q in zip(self.edges, self.edges[1:])]).T
            D[:, j] = 10 * np.log10(e / len(rom) / np.maximum(power, power.max() * 10 ** (FLOOR_DB / 10)))
        return X, D


def total(X, D):
    """並べる点。X の対数の 1 と D の 2dB を同じ重みにする"""
    return np.log(np.maximum(X, 0.5)).reshape(len(X), -1).mean(axis=1) + D.reshape(len(D), -1).mean(axis=1) / 2


def closeness(args):
    """混ぜて描いた 8 つの高さの差の、最も大きい区間の電力（山の区間に対する dB）"""
    base, moves, length = args
    ss.LENGTHS["pair"] = TAKES[length]
    y, rate = ss.render([base] * (2 * ss.PLACES) + [dict(base, **m) for m in moves], "pair")
    y = y[ss.PLACES:].astype(np.float64)
    e = [int(q * rate) for q in TAKES[length][2]]
    top = max(np.mean(y[0, a:b] ** 2) for a, b in zip(e, e[1:]))
    return [10 * np.log10(max(np.mean((q[a:b] - y[n % ss.PLACES, a:b]) ** 2) for a, b in zip(e, e[1:])) / top + 1e-12) for n, q in enumerate(y[ss.PLACES:])]


def around(v, width, top):
    return [q for q in range(v - width, v + width + 1) if 0 <= q <= top]


def steps(v):
    """今いる値 v のまわりで、一緒に振る欄の組"""
    out = [{"M.AR": range(4, 16), "M.DR": range(16), "M.KR": (0, 1)},
           {"M.DR": around(v["M.DR"], 2, 15), "M.SL": range(16), "M.KR": (0, 1)},
           {"M.SL": around(v["M.SL"], 2, 15), "M.RR": range(16)},
           {"M.TL": around(v["M.TL"], 3, 63), "M.FB": around(v["M.FB"], 1, 7), "M.KSL": range(4)},
           # TL の 4 段と SL の 1 段はどちらも 3dB。M.DR が速いと、下がりきった後は TL + 4 × SL の等しい値が同じ音になり、片方ずつ振っても出られない
           {"M.SL": around(v["M.SL"], 2, 15), "M.TL": [q for q in range(v["M.TL"] - 8, v["M.TL"] + 9, 4) if 0 <= q <= 63]},
           {"C.AR": around(v["C.AR"], 1, 15), "C.DR": around(v["C.DR"], 2, 15), "C.KR": (0, 1)},
           {"C.SL": around(v["C.SL"], 2, 15), "C.RR": around(v["C.RR"], 2, 15)}]
    return out


def solve(patch, log, turns=3, limit=420.0):
    """(見つけた値, 今の値の点, 見つけた値の点)"""
    t = time.time()
    base = patch.base
    at = dict(base)
    hard = patch.worst_blocks(3)
    with ProcessPoolExecutor(patch.workers) as pool:
        for turn in range(turns):
            before = dict(at)
            for i, fields in enumerate(steps(at)):
                names = list(fields)
                moves = [dict(zip(names, c)) for c in itertools.product(*fields.values())]
                voices = [ri.smallest(dict(at, **m))[0] for m in moves]
                # 規則で同じ音になる組（SL 0 のときの DR など）は 1 回だけ描く
                voices = [dict(q) for q in dict.fromkeys(tuple(sorted(v.items())) for v in [at] + voices)]
                X, D = patch.score(voices, hard, pool)
                o = np.argsort(total(X, D))[:16]
                X, D = patch.score([voices[j] for j in [0] + list(o)], None, pool)
                z = total(X, D)
                j = int(np.argmin(z))
                if j and z[j] < z[0] - 0.03:
                    new = voices[o[j - 1]]
                    log(f"      {' '.join(f'{n}:{at[n]}->{new[n]}' for n in op.FIELDS if at[n] != new[n])}  {z[0]:.2f} -> {z[j]:.2f} ({time.time() - t:.0f} s)")
                    at = new
                if time.time() - t > limit:
                    break
            if at == before or time.time() - t > limit:
                break
        X, D = patch.score([base, at], None, pool)
    z = total(X, D)
    return at, (float(z[0]), float(X[0].max())), (float(z[1]), float(X[1].max()))


def share(patch, ref, voices, pool):
    """voices ごとの (β, その誤差, 重み)。β は、ref からその値に替えたときの模型の差が、録音の内蔵音色と ref の差の中に何倍入っているか。ref が正しければ 0、
    その値が正しければ 1。区間ごとの雑音で重みを付け、誤差は対ごとの β の散らばりから出す。録音にあるのは録ったときの値との差なので、ref との差は模型で直す"""
    num, den, sq = np.zeros(len(voices)), np.zeros(len(voices)), np.zeros(len(voices))
    parts = []
    size = 20
    jobs = [([patch.base, ref] + voices[i:i + size], b, patch.length) for b in patch.blocks for i in range(0, len(voices), size)]
    drawn = iter(pool.map(template, jobs))
    for b in patch.blocks:
        noise, n, d = patch.data[b][1], patch.data[b][4], patch.pairs[b]
        w = np.zeros(n)
        for (q, r), v in zip(zip(patch.edges, patch.edges[1:]), noise):
            w[q:r] = 1 / v
        for i in range(0, len(voices), size):
            y = shift(next(drawn)[:, :, :n].mean(axis=1) * patch.gain, patch.lag[b])
            bare = without_step(d - (y[1] - y[0]))
            delta = without_step_free(y[2:] - y[1])
            top = (bare[:, None, :] * (delta * w)[None]).sum(axis=2)          # 対 × 候補
            parts.append((i, top, (delta * delta * w).sum(axis=1)))
    for i, top, e in parts:
        k = slice(i, i + top.shape[1])
        num[k] += top.sum(axis=0)
        den[k] += len(top) * e
    beta = num / np.maximum(den, 1e-30)
    for i, top, e in parts:
        k = slice(i, i + top.shape[1])
        sq[k] += ((top - beta[k] * e) ** 2).sum(axis=0)
    return beta, np.sqrt(sq) / np.maximum(den, 1e-30), den


def ties(parts, now, workers, log):
    """(録音と矛盾しない値の並び, そのうち最も小さいもの, 録音に最も近い値)。parts は短い音・長い音の Patch"""
    size = {"S": 60, "L": 12}
    ref = center = ss.plain(now)
    good, tried = [], set()
    start = time.time()
    name = lambda v: " ".join(f"{f}={v[f]}" for f in op.FIELDS if v[f] != ss.plain(now)[f]) or "now"     # noqa: E731
    with ProcessPoolExecutor(workers) as pool:
        for turn in range(12):
            if time.time() - start > LIMIT:
                # 帰還の強い音色は、音ごとに波形が変わって β の誤差が大きく、基準が行き来して終わらない（YM2413B の 15 で 70 分）
                log(f"      stopped after {LIMIT:.0f} s; the value is left as it is")
                return [], None, ss.plain(now)
            voices = [ss.plain(dict(center, **m)) for m in ss.near_values(center)]
            voices = [dict(q) for q in dict.fromkeys(tuple(sorted(v.items())) for v in [center] + voices) if q not in tried]
            fresh = {tuple(sorted(v.items())) for v in voices}
            if center != ref:
                # 2 巡目からは、最小の値を探すだけなので、今の最小より小さい値だけを比べる
                voices = [v for v in voices if op.encode(v) < op.encode(center)]
                if not voices:
                    break
            moved = None
            for patch in parts:
                n, length = size[patch.length], patch.length
                jobs = [(ref, [{f: v[f] for f in op.FIELDS if v[f] != ref[f]} for v in voices[i:i + n]], length) for i in range(0, len(voices), n)]
                level = np.array([v for part in pool.map(closeness, jobs) for v in part])
                hidden = level < HIDDEN_DB
                test = [v for v, q in zip(voices, level) if HIDDEN_DB <= q <= FAR_DB]
                beta, err, weight = share(patch, ref, test, pool) if test else (np.zeros(0),) * 3
                # ref より録音に近い値があれば、最も近いものを新しい基準にして、やり直す
                gain = np.where(beta - 0.5 > 3 * np.maximum(err, 0.02), (2 * beta - 1) * weight, 0)
                if len(gain) and gain.max() > 0:
                    i = int(np.argmax(gain))
                    moved = test[i]
                    log(f"      {length}: closer to the recording: {name(moved)} (beta {beta[i]:.2f} +- {err[i]:.2f})")
                    break
                keep = [v for v, q in zip(voices, hidden) if q] + [v for v, x, e in zip(test, beta, err) if x > 1 - max(SIGMA * e, SLOP)]
                log(f"      {length}: {len(voices)} values around {name(center)}, {len(test)} compared, {len(keep)} left")
                voices = keep
            if moved:
                if any(moved == r for r in (ref,)):
                    break
                ref = center = moved
                good, tried = [], set()
                continue
            tried |= fresh
            good += voices
            best = min(good, key=op.encode)
            if op.encode(best) >= op.encode(center):
                break
            center = best
    return good, (min(good, key=op.encode) if good else None), ref


def excess(now):
    """差が雑音をどれだけ越えるか（dB）。now の最後の軸は (差, 雑音)。雑音が NOISE_FLOOR より小さい所は NOISE_FLOOR と比べる"""
    now = np.asarray(now)
    return now[..., 0] - np.maximum(now[..., 1], NOISE_FLOOR)


def summary(name, k, patch):
    over = excess(patch.now)
    bad = [(float(over[j, s]), float(patch.now[j, s, 0]), b, s) for j, b in enumerate(patch.blocks) for s in range(over.shape[1]) if over[j, s] > OVER_DB[patch.length]]
    pairs = min(patch.data[b][5] for b in patch.blocks)
    return (f"{name} {k:2d}: " + (f"{len(bad):2d} places differ; the largest " + ", ".join(f"b{b} seg{s} {v:.0f} dB (+{o:.0f})" for o, v, b, s in sorted(bad, key=lambda r: -r[1])[:5])
                                  if bad else "no difference above the noise") + f"   [noise {np.median(patch.now[:, :, 1]):.0f} dB, pairs {pairs}]"), len(bad)


def run_ties(args, name, patches, values):
    for k in patches:
        t = time.time()
        now = ri.smallest(values[str(k)])[0]
        part = {}
        for length in TAKES:
            takes = {}
            for rec in args.rec:
                meta = json.loads(Path(rec).with_suffix(".notes.json").read_text(encoding="utf-8"))
                if meta["length"] != length or str(k) not in meta["voices"]:
                    continue
                # 今の値と、鳴らし通した音で同じ値で録った録音だけを使う。長い音は、頭の欄だけが後で替わったものなら、その値を基にして読む
                sung = ri.smallest(meta["voices"][str(k)])[0]
                if length == "S" and sung != now:
                    continue
                voice = sung
                for key, v in load(rec, length, meta["plan"]).items():
                    if key[0] == k:
                        takes.setdefault(key, []).extend(v)
            part[length] = Patch(voice, k, takes, length, args.gain, args.workers) if takes else None
        for p in part.values():
            if p:
                print(f"  {p.length}: " + summary(name, k, p)[0], flush=True)
        good, best, ref = ties([p for p in part.values() if p], now, args.workers, lambda q: print(q, flush=True))
        if ref != ss.plain(now):
            print("    nearest to the recording: " + " ".join(f"{n}:{now[n]}->{ref[n]}" for n in op.FIELDS if ref[n] != now[n]), flush=True)
        change = {n: (now[n], best[n]) for n in op.FIELDS if best and best[n] != now[n]}
        own = ss.plain(now) in good
        print(f"{name} {k}: {len(good)} values agree with the recordings" + ("" if own else " (the present value does NOT)") + "; "
              + ("smallest " + " ".join(f"{b:02X}" for b in op.encode(best)) + ("  " + " ".join(f"{n}:{a}->{b}" for n, (a, b) in change.items()) if change else "  as it is") if best else "none")
              + f" ({time.time() - t:.0f} s)", flush=True)
        for v in sorted(good, key=op.encode)[:8]:
            print("      " + " ".join(f"{b:02X}" for b in op.encode(v)) + "  " + " ".join(f"{n}={v[n]}" for n in op.FIELDS if v[n] != now[n]))
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / f"ties_{name}_{k}.json").write_text(json.dumps({"now": now, "best": best, "nearest": ref, "good": good}), encoding="utf-8")
    return 0


def keep_hidden(best, now):
    """best の DR・SL・EGT・RR を、鳴らし通した音で now と同じ側だけ now の値にする"""
    out, same = dict(best), ss.plain(now)
    for o in "MC":
        names = [f"{o}.{n}" for n in ("DR", "SL", "EG", "RR")]
        if all(same[f] == best[f] for f in names):
            out.update({f: now[f] for f in names})
    return out


def apply(args, name, patches, values):
    path = Path(args.values)
    for k in patches:
        found = None
        for stem in (f"ties_{name}_{k}.json", f"exact_{name}_{k}.json"):
            if (Path(args.out) / stem).exists():
                found = json.loads((Path(args.out) / stem).read_text(encoding="utf-8"))
        if not found or not found.get("best"):
            print(f"{name} {k}: no result; left as it is")
            continue
        best = found["best"]
        group = found.get("good") or found.get("same") or [best]
        near = found.get("nearest") or best
        loose = sorted({f for v in group for f in op.FIELDS if ri.smallest(ss.plain(v))[0][f] != best[f]}, key=list(op.FIELDS).index)
        entry = values[str(k)]
        best = keep_hidden(best, ri.image(entry)[0])
        change = {f: (entry[f], best[f]) for f in op.FIELDS if entry[f] != best[f]}
        entry.update({f: best[f] for f in op.FIELDS})
        entry.pop("ties", None)
        if loose:
            entry["ties"] = [[loose, [[best[f] for f in loose], [near[f] for f in loose]]]]
        print(f"{name} {k}: " + (" ".join(f"{f}:{a}->{b}" for f, (a, b) in change.items()) or "unchanged") + (f"; same-sounding fields {', '.join(loose)}" if loose else ""))
    rows = ",\n".join(f'  "{q}": ' + json.dumps(x) for q, x in values.items())
    path.write_bytes(("{\n" + rows + "\n}\n").encode("utf-8"))
    return 0


def fields(text):
    return {n: int(v) for n, v in (q.split("=") for q in text.split(",") if q)}


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="内蔵音色とユーザー音色の差から、本当の値を探す")
    ap.add_argument("cmd", choices=["record", "now", "table", "solve", "ties", "apply", "env", "limit"])
    ap.add_argument("--values")
    ap.add_argument("--patch")
    ap.add_argument("--null-rec", nargs="+", default=[], help="env で比べる、内蔵音色どうしの録音")
    ap.add_argument("--from", dest="sources", nargs="+", default=[], help="limit で、チップごとに書いた偶然の標本を合わせて線を選ぶ")
    ap.add_argument("--port")
    ap.add_argument("--device")
    ap.add_argument("--rec", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--length", choices=list(TAKES), default="S")
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--blocks", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--grid", action="append", default=[], metavar='"FIELD=RANGE ..."')
    ap.add_argument("--at", default="", help="table で、格子の基にする値")
    ap.add_argument("--gain", type=float, default=mh.PAIR_GAIN)
    ap.add_argument("--null", action="store_true", help="record で、対の 2 音とも内蔵音色にする")
    ap.add_argument("--first", metavar="K@S", help="record で、内蔵音色 K で鳴らし始め、S 秒後に的の音色へ替える")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--shown", type=int, default=16)
    args = ap.parse_args(argv)
    if args.cmd == "limit" and args.sources:
        return 0 if pe.choose([json.loads(Path(q).read_text(encoding="utf-8")) for q in args.sources]) else 1
    if not args.patch or (args.cmd != "env" and not args.values):
        ap.error(f"{args.cmd} needs --patch" + ("" if args.cmd == "env" else " and --values"))
    if args.cmd == "env":
        pe.env(args.rec, [int(k) for k in args.patch.split(",")], args.null_rec, args.out)
        return 0
    values = json.loads(Path(args.values).read_text(encoding="utf-8"))
    patches = [int(k) for k in args.patch.split(",")]
    blocks = [int(b) for b in args.blocks.split(",")]
    name = Path(args.values).stem
    if args.cmd == "record":
        first = (int(args.first.split("@")[0]), float(args.first.split("@")[1])) if args.first else None
        sg, plan = song(values, patches, blocks, args.pairs, args.length, args.null, first)
        wav = Path(args.out)
        wav.parent.mkdir(parents=True, exist_ok=True)
        used = {str(k): ri.image(values[str(k)])[0] for k in patches}
        wav.with_suffix(".notes.json").write_text(json.dumps({"plan": plan, "length": args.length, "voices": used, "null": args.null, "first": first}), encoding="utf-8")
        mf.record_if_needed(sg, wav, args.port, args.device)
        print(f"{wav}: {len(plan)} notes, {sg.time / mf.R:.0f} s")
        return 0
    if args.cmd == "limit":
        samples = pe.limit_samples(name, args.rec, patches, args.gain, args.workers)
        Path(args.out).write_text(json.dumps(samples), encoding="utf-8")
        pe.choose([samples])
        return 0
    if args.cmd == "ties":
        return run_ties(args, name, patches, values)
    if args.cmd == "apply":
        return apply(args, name, patches, values)
    takes, used = {}, {}
    for rec in args.rec:
        meta = json.loads(Path(rec).with_suffix(".notes.json").read_text(encoding="utf-8"))
        if meta.get("first"):
            raise SystemExit(f"{rec}: recorded with --first; only env and specdiff.py read it")
        if not any(str(k) in meta["voices"] for k in patches):
            continue
        for k in patches:
            if str(k) in meta["voices"]:
                if used.setdefault(k, meta["voices"][str(k)]) != meta["voices"][str(k)]:
                    raise SystemExit(f"{rec}: patch {k} was recorded with other values than in the other recordings")
        for key, v in load(rec, meta["length"], meta["plan"]).items():
            takes.setdefault(meta["length"], {}).setdefault(key, []).extend(v)
    if len(takes) > 1 and args.cmd != "now":
        raise SystemExit(f"{args.cmd} reads recordings of one length at a time")
    for k, length in ((k, length) for k in patches for length in TAKES if any(key[0] == k for key in takes.get(length, {}))):
        # 差は、録ったときのユーザー音色の値に対して読む（values が後で替わっていても正しい）
        patch = Patch(used[k], k, takes[length], length, args.gain, args.workers, blocks)
        line, bad = summary(name, k, patch)
        print((f"{length}: " if len(takes) > 1 else "") + line, flush=True)
        if args.cmd == "solve" and bad:
            at, z0, z1 = solve(patch, lambda q: print(q, flush=True))
            change = {n: (used[k][n], at[n]) for n in op.FIELDS if at[n] != used[k][n]}
            print(f"    score {z0[0]:.2f} (worst X {z0[1]:.0f}) -> {z1[0]:.2f} (worst X {z1[1]:.0f})  " + " ".join(f"{n}:{a}->{b}" for n, (a, b) in change.items()), flush=True)
            if args.out:
                Path(args.out).mkdir(parents=True, exist_ok=True)
                (Path(args.out) / f"solve_{name}_{k}.json").write_text(json.dumps({"from": used[k], "to": at, "before": z0, "after": z1}), encoding="utf-8")
        if args.cmd == "table":
            for j, b in enumerate(patch.blocks):
                print(f"    block {b}: " + " ".join(f"{v:6.1f} ({n:5.1f})" for v, n in patch.now[j]))
            at = dict(used[k], **fields(args.at))
            moves = [{}, at] + [dict(at, **m) for g in args.grid for m in hh.grid(g)]
            moves = [dict(q) for q in dict.fromkeys(tuple(sorted(m.items())) for m in moves)]
            X, D = patch.score(moves)
            z = total(X, D)
            for i in np.argsort(z)[:args.shown]:
                print(f"   {z[i]:6.2f}  D {D[i].mean():6.2f}  log X {np.log(np.maximum(X[i], 0.5)).mean():5.2f}  worst X {X[i].max():7.1f}  "
                      + (" ".join(f"{n}={moves[i][n]}" for n in op.FIELDS if moves[i] and moves[i][n] != used[k][n]) or "now"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
