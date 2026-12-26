"""音の頭を模型（Nuked-OPLL のユーザー音色）でたくさん描き、実チップの録音の頭と比べて候補を絞る。

headhit は実チップで 1 候補 1 秒かかり、当たるまで範囲を広げるには遅い。ここでは模型で 1 候補 20ms ほどの曲を並べて描き、録音の音（的）と、帯域を BAND に
絞った波形で比べる。模型は候補のユーザー音色だけを描く。内蔵音色は描かない。
揃え方は headhit の --pairwise と同じく、組ごとに最も差の小さいずれを取る。大きさは GAIN 倍に固定する。模型と録音の大きさの比は経路で決まる定数で、
答えの分かる組では 0.68 ± 0.03 だった（RE1 と DUO-CAPTURE、YMF281 のスロット。ほかの経路では測り直す）。組ごとに合わせると、値のばらばらな候補が偶然 −12dB まで
近づいた。
"""
import argparse
import json
import os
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
import hwcheck  # noqa: E402
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import voicefit as vf  # noqa: E402

ENGINE = ROOT.parent / "NukedEngine" / "build" / "bin" / "Release" / "NukedEngineApi.dll"
CLOCK = 3579545
CHIP_RATE = CLOCK // 72              # 模型の本来の標本化周波数（49715Hz）。1Hz でも違う値を頼むと補間が入り、同じ音色でも音ごとに波形が変わる
RATE = 48000
BAND = (300.0, 9000.0)
# 1 候補の枠の頭から（秒）。KILL_OFF を 0.006 に縮めると、モジュレータが底まで落ちきる前に次のキーオンが来て、立ち上がりが 1 段速い AR の形になる
# （長い時間で描いた頭との差が −4〜−21dB。0.012 では −26dB より小さい）
KILL_ON, KILL_OFF, VOICE, KEY = 0.0005, 0.012, 0.016, 0.0175
KILL_BLOCK = 7                       # 前の音を底まで落とす音は、速さの上がる高いブロックで鳴らす
BEFORE = 0.002                       # キーオンの前から切り出す秒数
BATCH = 400
GAIN = 0.677
# 録音の経路のコンデンサ 2 段の角の周波数（Hz）。模型には無いので、描いた波形に掛ける。掛けないと、ブロック 4 以下の頭は正しい値でも −8dB までしか合わず、
# 1 段遅い AR が選ばれる。RE1 の YM2413B と DUO-CAPTURE で、答えの分かるユーザー音色から測った（掛けて −21dB）。ほかの経路では測り直す
COUPLING = (45.0, 50.0)
# 台ごとに測る経路の値（coupling.py --save が書く）。置き場は環境変数 OPLL_BOARD、無ければこの隣の board.json。ファイルが無ければ、上の COUPLING と
# 下の PAIR_GAIN（RE1・DUO-CAPTURE で測った値）を使う
BOARD = Path(os.environ.get("OPLL_BOARD") or Path(__file__).resolve().parent / "board.json")
PAIR_GAIN = 0.773                     # 経路の高域通過つきの模型に対する、録音の大きさ（pairdiff・samesound・headfit の既定）
if BOARD.exists():
    _board = json.loads(BOARD.read_text(encoding="utf-8"))
    COUPLING = tuple(float(c) for c in _board.get("coupling", COUPLING))
    PAIR_GAIN = float(_board.get("gain", PAIR_GAIN))
SEARCH_MS = 0.6                      # 的も候補も自分の立ち上がりで揃えた後の、ずれの探す幅
ONSET = 0.35                         # 立ち上がりとする大きさ（その音の BAND の山に対する比）


def render(voices, block, head, seed=0):
    """voices を順に鳴らした模型の頭（候補 × 標本、RATE Hz、キーオンの BEFORE 秒前から head 秒）。キーオンの位置は音ごとに少しずらす"""
    from fmengine import FmEngine
    rng = np.random.default_rng(seed)
    period = KEY + head + 0.001
    fnum = mf.FNUM
    out = []
    with FmEngine(str(ENGINE), CHIP_RATE) as eng:
        chip = eng.add_chip("OPLLP", CLOCK)
        rate = eng.sample_rate
        done = 0
        audio = []

        def run(to):
            nonlocal done
            if to > done:
                left, _ = eng.generate(to - done)
                audio.append(np.frombuffer(left, dtype=np.float32).astype(np.float64) if not isinstance(left, np.ndarray) else left)
                done = to

        def w(r, v):
            eng.write(chip, r, v)
        w(0x0F, 0x02)
        w(0x0E, 0x00)
        w(0x30, 0x00)
        w(0x10, fnum & 0xFF)
        kill = op.encode(vf.KILL)
        hi = (KILL_BLOCK << 1) | (fnum >> 8)
        key = (block << 1) | (fnum >> 8)
        marks = []
        t = 64
        for v in voices:
            run(t)
            for i, b in enumerate(kill):
                w(i, b)
            w(0x20, hi)
            run(t + int(KILL_ON * rate))
            w(0x20, 0x10 | hi)
            run(t + int(KILL_OFF * rate))
            w(0x20, hi)
            run(t + int(VOICE * rate))
            for i, b in enumerate(op.encode(v)):
                w(i, b)
            w(0x20, key)
            on = t + int(KEY * rate) + int(rng.integers(0, 64))
            run(on)
            w(0x20, 0x10 | key)
            marks.append(on)
            end = on + int(head * rate)
            run(end)
            w(0x20, key)
            t = end + 16
    x = np.concatenate(audio)
    n0, n1 = int(BEFORE * rate), int(head * rate)
    for on in marks:
        out.append(x[on - n0:on + n1])
    return np.array(out), rate


def couple(a, rate):
    """1 行 1 音の波形に、COUPLING の高域通過を掛ける。キーオンの前の平均を無音とみなす"""
    a = a - a[:, :int(BEFORE * rate * 0.8)].mean(axis=1, keepdims=True)
    for c in COUPLING:
        k = np.exp(-2 * np.pi * c / rate)
        low = np.zeros(len(a))
        out = np.empty_like(a)
        for i in range(a.shape[1]):
            low = k * low + (1 - k) * a[:, i]
            out[:, i] = a[:, i] - low
        a = out
    return a


def resample(a, rate, to=RATE):
    """最後の軸を rate から to へ、FFT で変える。rate が CHIP_RATE なら、チップの本当の標本化周波数（CLOCK ÷ 72）とみなす。
    変えた後の長さは整数なので、そのまま丸めると速さが最大 0.5 標本ぶんずれる（0.3 秒の高い音の終わりで位相が合わなくなる）。後ろに 0 を足して、丸めの誤差が
    最も小さい長さで変える"""
    n = a.shape[-1]
    ratio = to / (CLOCK / 72 if rate == CHIP_RATE else rate)
    size = np.arange(n, n + 600)
    err = np.abs(size * ratio - np.round(size * ratio))
    full = int(size[int(np.argmin(err + 1e-7 * (size - n)))])
    m = int(round(full * ratio))
    A = np.fft.rfft(a, full, axis=-1)
    B = np.zeros(a.shape[:-1] + (m // 2 + 1,), dtype=complex)
    k = min(A.shape[-1], B.shape[-1])
    B[..., :k] = A[..., :k]
    return (np.fft.irfft(B, m, axis=-1) * m / full)[..., :int(n * ratio)]


def read_chip(wav):
    """録音を読み、中央値を引いて RATE に揃える（模型の描画は 49716Hz）。後ろに 1 秒の無音を足す"""
    rate, x = hwcheck.read_wav(str(wav))
    x = np.asarray(x, dtype=float)
    x = np.concatenate([x - np.median(x), np.zeros(rate)])
    return x if rate == RATE else resample(x, rate)


def band(a, rate=RATE):
    """最後の軸を BAND に絞る。両端 1ms をなだらかにする"""
    n = a.shape[-1]
    e = int(0.001 * rate)
    t = np.ones(n)
    t[:e] = np.linspace(0, 1, e)
    t[-e:] = np.linspace(1, 0, e)
    A = np.fft.rfft((a - a[..., :e].mean(axis=-1, keepdims=True)) * t, axis=-1)
    f = np.fft.rfftfreq(n, 1 / rate)
    g = 1 / (1 + (BAND[0] / np.maximum(f, 1.0)) ** 4) / (1 + (f / BAND[1]) ** 8)
    return np.fft.irfft(A * g, n, axis=-1)


class Targets:
    """録音から切り出した的の音（BAND に絞った、キーオンの前後）。ms は比べる区間（的の立ち上がりから）"""

    def __init__(self, heads, onset, window_ms):
        self.a = onset + int(window_ms[0] * RATE / 1000)
        self.b = onset + int(window_ms[1] * RATE / 1000)
        self.seg = heads[:, self.a:self.b]
        self.power = (self.seg ** 2).sum(axis=1)
        self.search = int(SEARCH_MS * RATE / 1000)
        n = 1
        while n < (self.b - self.a) + 2 * self.search + 8:
            n *= 2
        self.n = n
        self.F = np.conj(np.fft.rfft(self.seg, n, axis=1))

    def best(self, s, center):
        """s（BAND に絞った模型の頭）との差の最小（dB）と、その的の番号・大きさの比。center は s の中で的の立ち上がりに当たる所"""
        a = center + (self.a - self.onset0)
        lo = a - self.search
        wide = s[lo:lo + (self.b - self.a) + 2 * self.search]
        c = np.fft.irfft(np.fft.rfft(wide, self.n)[None, :] * self.F, self.n, axis=1)[:, :2 * self.search + 1]
        e = np.convolve(wide ** 2, np.ones(self.b - self.a), mode="valid")[:2 * self.search + 1]
        d = 1 - (2 * GAIN * c - GAIN ** 2 * e[None, :]) / self.power[:, None]
        m, k = np.unravel_index(int(np.argmin(d)), d.shape)
        return 10 * float(np.log10(max(d[m, k], 1e-9))), int(m), float(c[m, k] / (e[k] + 1e-20))


def load_heads(wav, plan, want, shift, head):
    """録音から、plan のうち want(番号) が真の音の頭を切り出す。(番号の並び, 頭)"""
    rate, x = hwcheck.read_wav(str(wav))
    x = np.asarray(x, dtype=float)
    x = x - np.median(x)
    plan = vf.drop_late(plan, Path(wav), lambda t: None)
    s = hh.head_shift(vf.highpass(x, rate), rate, [t for v, _, t in plan if v < 0], shift)
    n0, n1 = int((BEFORE + 0.002) * rate), int(head * rate)
    ids, out = [], []
    for v, _, t in plan:
        if want(v):
            i = int(round((t + s) * rate))
            ids.append(v)
            out.append(x[i - n0:i + n1])
    return ids, np.array(out)


def onset_of(y):
    """BAND に絞った 1 音の立ち上がり（標本）"""
    a = np.abs(y)
    return int(np.argmax(a > ONSET * a.max()))


def align(heads, before=96, window_ms=3.5):
    """録音の頭を BAND に絞り、音ごとに自分の立ち上がりで揃えて切り直す。(頭, 立ち上がりの位置)。キーオンは音ごとに 1ms ほど前後するので、同じ時刻で切ると、
    始まりの遅い音の、まだ形の出ていない所に候補が合ってしまう"""
    after = int((window_ms + 1.5) * RATE / 1000)
    out = []
    for y in band(heads):
        o = onset_of(y)
        if o - before >= 0 and o + after <= len(y):
            out.append(y[o - before:o + after])
    return np.array(out), before


def work(args):
    global GAIN, BAND, COUPLING
    moves, base, block, head, seed, tfile, window, GAIN, BAND, COUPLING = args
    d = np.load(tfile)
    tg = Targets(d["heads"], int(d["onset"]), window)
    tg.onset0 = int(d["onset"])
    raw, rate = render([dict(base, **m) for m in moves], block, head, seed)
    y = band(resample(couple(raw, rate), rate))
    res = []
    for q in y:
        c = onset_of(q)
        c = int(np.clip(c, tg.search + 2 + max(tg.onset0 - tg.a, 0), len(q) - (tg.b - tg.onset0) - tg.search - 2))
        res.append(tg.best(q, c))
    return res


def search(moves, base, block, heads, window, head=None, workers=4, seed=0):
    """moves の全部を模型で描き、的と比べる。[(差 dB, 的の番号, 大きさの比)]"""
    import tempfile
    head = head or max(0.008, window[1] / 1000 + 0.0035)
    with tempfile.TemporaryDirectory() as tmp:
        tfile = str(Path(tmp) / "t.npz")
        cut, onset = align(heads, before=max(96, int((1 - window[0]) * RATE / 1000)), window_ms=window[1])
        if not len(cut):
            raise ValueError(f"no target note has its onset with {window[1] + 1.5:g} ms after it; the notes were cut at the wrong place or too short")
        np.savez(tfile, heads=cut, onset=onset)
        jobs = [(moves[i:i + BATCH], base, block, head, seed + i, tfile, window, GAIN, BAND, COUPLING) for i in range(0, len(moves), BATCH)]
        with ProcessPoolExecutor(workers) as ex:
            return [r for part in ex.map(work, jobs) for r in part]


def main(argv=None):
    global GAIN, BAND, COUPLING
    ap = argparse.ArgumentParser(description="模型で頭をたくさん描いて、録音の頭に近い候補を絞る")
    ap.add_argument("--values", required=True)
    ap.add_argument("--patch", type=int, required=True)
    ap.add_argument("--grid", action="append", required=True, metavar='"FIELD=RANGE ..."')
    ap.add_argument("--set", default="", metavar="FIELD=V,...")
    ap.add_argument("--targets", required=True, help="的の頭の .npz（heads。estimate/modelhead.py の load_heads で作る）")
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--window", default="0-3.5", help="比べる区間（ms）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shown", type=int, default=20)
    ap.add_argument("--gain", type=float, default=GAIN, help="模型に対する録音の大きさ（負なら向きが逆。リズムの出口は旋律の −2 倍）")
    ap.add_argument("--band", default="300-9000", help="比べる帯域（Hz）。下を 0 にすると、キーオンの前の平均だけを引く。低い音の、変調の消え残りを見るときに使う")
    ap.add_argument("--coupling", default=",".join(f"{c:g}" for c in COUPLING), help="経路のコンデンサの角の周波数（Hz、カンマ区切り。空なら掛けない）")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    GAIN = args.gain
    BAND = tuple(float(v) for v in args.band.split("-"))
    COUPLING = tuple(float(v) for v in args.coupling.split(",") if v)
    sets = {n: int(v) for n, v in (p.split("=") for p in args.set.split(",") if p)}
    base = dict(vf.base_voice(json.loads(Path(args.values).read_text(encoding="utf-8")), args.patch), **sets)
    moves = []
    for g in args.grid:
        moves += hh.grid(g)
    moves = [dict(q) for q in dict.fromkeys(tuple(sorted(m.items())) for m in moves)]
    heads = np.load(args.targets)["heads"]
    window = tuple(float(v) for v in args.window.split("-"))
    t = time.time()
    res = search(moves, base, args.block, heads, window, workers=args.workers)
    print(f"{len(moves)} candidates against {len(heads)} notes, block {args.block}, {window[0]:g}-{window[1]:g} ms: {time.time() - t:.0f} s")
    order = sorted(range(len(moves)), key=lambda i: res[i][0])
    for i in order[:args.shown]:
        print(f"  {res[i][0]:6.1f} dB  x{res[i][2]:.3f}  {moves[i]}")
    if args.json:
        Path(args.json).write_text(json.dumps([[moves[i], res[i][0], res[i][2]] for i in order[:5000]]), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
