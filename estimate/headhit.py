"""帰還の雑音で始まる音色の頭を、たくさんの内蔵音色の音と比べて、同じ波形になる候補を探す。

    py estimate/headhit.py --values V.json --patch K --grid "FIELD=RANGE FIELD=RANGE ..." [--grid ...] --port P --device N --out REC.wav
        [--set FIELD=V,...] [--block 4] [--repeat 1] [--rom-repeat 55] [--truth] [--reuse-only] [--json OUT]

--grid の欄の組を総当たりし、全部の --grid の候補を 1 本の曲にする。RANGE は voicefit と同じ（0-15、3|4、7）。

帰還の強いモジュレータが最大の大きさで鳴る頭（YMF281 の 14 の 0〜2ms）は、キーオンの位置で何種類かの波形に分かれ、値が 1 段違うと別の波形になる。
内蔵音色の音が少ないと、正しい候補の音と同じ種類の音が無くて外れて見える。55 音並べると、内蔵音色のどの音にも同じ波形（−8dB 以内）の相手があった。
候補の音ごとに、キーオンからの WINDOWS の区間で最も近い内蔵の音との差（差の電力 ÷ 内蔵の電力）を出し、HIT dB 以内なら当たりとする。
揃え方は voicefit と同じく音の全体の相互相関（頭の後の持続が合っている音色で使う）。区間は、内蔵の音の平均の立ち上がりから数える。
--pairwise は、音の全体でなく、最初の区間の波形どうしを組ごとに揃える（PAIR_SEARCH の幅で、最も差の小さいずれを取る）。雑音が鳴り続け、頭の後も
揃わない音色（YMF281 の 15）のため。--windows で区間を替える（例 0-3,3-6,6-12。ms）。
--truth は道具の確かめで、内蔵音色の代わりに values と --set の値のユーザー音色を的にする。
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import modfit as mf  # noqa: E402
import voicefit as vf  # noqa: E402
import hwcheck  # noqa: E402

WINDOWS = ((0.0, 1.0), (1.0, 2.0), (2.0, 2.5), (2.5, 4.0))      # ms
HIT = -8.0
HOLD = 0.1
LEAD = 0.03                          # 予定のキーオンのこれだけ前から取る（秒）。低い音では find_shift が 10ms ほどずれることがある
SHOWN = 12
ONSET_HZ = 1000.0
SHIFT_RANGE = 0.03                   # 秒
PAIR_SEARCH = 0.0015                 # 秒
PAIR_UP = 4                          # 組ごとに揃えるときの、標本の細かさの倍率


def grid(text):
    items = [(n, vf.parse_range(r)) for n, r in (p.split("=") for p in text.split())]
    return [dict(zip([n for n, _ in items], c)) for c in itertools.product(*[r for _, r in items])]


def head_shift(x, rate, times, around):
    """録音と曲の時刻のずれを、around の ±SHIFT_RANGE の中で、キーオンの直後に高い成分が増える量が最も大きい所に取る。voicefit の find_shift は
    全体の大きさの立ち上がりを見るので、低い音では押す長さだけずれた所（離した後）を選ぶことがある（ブロック 0 の 27Hz で 0.1 秒ずれた）"""
    X = np.fft.rfft(x)
    X[np.fft.rfftfreq(len(x), 1 / rate) < ONSET_HZ] = 0
    total = np.concatenate([[0.0], np.cumsum(np.fft.irfft(X, len(x)) ** 2)])
    times = np.asarray(times)

    def energy(a, b):
        i = np.clip(((times + a) * rate).astype(int), 0, len(x))
        j = np.clip(((times + b) * rate).astype(int), 0, len(x))
        return float(np.median(total[j] - total[i]))
    shifts = around + np.arange(-SHIFT_RANGE, SHIFT_RANGE, 0.00025)
    return float(shifts[int(np.argmax([energy(s, s + 0.002) - energy(s - 0.004, s - 0.002) for s in shifts]))])


def upsample(s, k):
    n = len(s)
    X = np.zeros(n * k // 2 + 1, dtype=complex)
    S = np.fft.rfft(s)
    X[:len(S)] = S
    return np.fft.irfft(X, n * k) * k


class PairMatch:
    """最初の区間の波形どうしを組ごとに揃え、そのずれのまま各区間の差を出す"""

    def __init__(self, roms, sides, rate):
        self.k, self.pad = PAIR_UP, int(PAIR_SEARCH * rate) * PAIR_UP
        self.sides = [(i * self.k, j * self.k) for i, j in sides]
        self.roms = np.array([upsample(r, self.k) for r in roms])
        i, j = self.sides[0]
        self.n = 1
        while self.n < (j - i) + 2 * self.pad:
            self.n *= 2
        self.heads = np.conj(np.fft.rfft(self.roms[:, i:j], self.n, axis=1))
        self.power = np.array([[(r[a:c] ** 2).sum() for a, c in self.sides] for r in self.roms])

    def near(self, s, skip=None):
        s = upsample(s, self.k)
        i, j = self.sides[0]
        wide = s[i - self.pad:j + self.pad]
        corr = np.fft.irfft(np.fft.rfft(wide, self.n)[None, :] * self.heads, self.n, axis=1)[:, :2 * self.pad + 1]
        energy = np.convolve(wide ** 2, np.ones(j - i), mode="valid")[:2 * self.pad + 1]
        e = (self.power[:, :1] + energy[None, :] - 2 * corr) / self.power[:, :1]
        if skip is not None:
            e[skip] = np.inf
        m, lag = np.unravel_index(int(np.argmin(e)), e.shape)
        d = lag - self.pad
        return [10 * float(np.log10(((self.roms[m, a:c] - s[a + d:c + d]) ** 2).sum() / self.power[m, w] + 1e-12)) for w, (a, c) in enumerate(self.sides)]


def main(argv=None):
    global WINDOWS, HOLD
    ap = argparse.ArgumentParser(description="帰還の雑音で始まる頭が内蔵音色と同じ波形になる候補を探す")
    ap.add_argument("--values", required=True)
    ap.add_argument("--patch", type=int, required=True)
    ap.add_argument("--grid", action="append", required=True, metavar='"FIELD=RANGE ..."')
    ap.add_argument("--set", default="", metavar="FIELD=V,...")
    ap.add_argument("--port", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--rom-repeat", type=int, default=55)
    ap.add_argument("--truth", action="store_true")
    ap.add_argument("--pairwise", action="store_true", help="頭の波形どうしを組ごとに揃える")
    ap.add_argument("--windows", help="区間（ms）。a-b を , で並べる")
    ap.add_argument("--hold", type=float, default=HOLD, help="押す秒数")
    ap.add_argument("--shown", type=int, default=SHOWN)
    ap.add_argument("--shift", type=float, help="録音と曲の時刻のずれの見当（秒）。この近くだけを探す。低い音で要る。同じ台の高い音の録音が出した値を渡す")
    ap.add_argument("--reuse-only", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    mf.REUSE_ONLY = args.reuse_only
    HOLD = args.hold
    vf.set_hold(HOLD)
    if args.windows:
        WINDOWS = tuple(tuple(float(v) for v in w.split("-")) for w in args.windows.split(","))
    sets = {n: int(v) for n, v in (p.split("=") for p in args.set.split(",") if p)}
    base = dict(vf.base_voice(json.loads(Path(args.values).read_text(encoding="utf-8")), args.patch), **sets)
    moves = []
    for g in args.grid:
        moves += [m for m in grid(g) if m not in moves]
    voices = [dict(base, **m) for m in moves]
    song, plan = vf.song(dict(base) if args.truth else args.patch, voices, [args.block], args.repeat, args.rom_repeat)
    wav = Path(args.out)
    print(f"patch {args.patch}{' (truth)' if args.truth else ''}; {args.port}; block {args.block}; {len(voices)} candidates, {song.time / mf.R:.0f} s", flush=True)
    mf.record_if_needed(song, wav, args.port, args.device)
    plan = vf.drop_late(plan, wav, lambda t: print(t, flush=True))
    rate, x = hwcheck.read_wav(str(wav))
    x = np.asarray(x, dtype=float)
    x = vf.highpass(x - np.median(x), rate)
    shift = vf.find_shift(x, rate, plan) if args.shift is None else head_shift(x, rate, [t for v, _, t in plan if v < 0], args.shift)
    span = LEAD + HOLD
    notes = [(v, t + shift - LEAD) for v, _, t in plan]
    first = vf.cut(x, rate, next(t for v, t in notes if v < 0), span)
    shape = (lambda s: vf.envelope(s, rate)) if args.pairwise else (lambda s: s)
    lags = np.array([vf.lag_of(shape(first), shape(vf.cut(x, rate, t, span)), rate) for _, t in notes])
    middle = np.median(lags)
    cuts = [(v, vf.shifted(x, rate, t, span, lag - middle)) for (v, t), lag in zip(notes, lags)]
    roms = np.array([s for v, s in cuts if v < 0])
    # 立ち上がりは高い成分の大きさで決める。全体の大きさで決めると、低い音では基本の波の途中を、頭から探すと前の音の残りやハムを拾う
    # 窓の端で波が切れた段差も高い成分になるので、端をなだらかにしてから取る
    edge = int(0.005 * rate)
    taper = np.ones(roms.shape[1])
    taper[:edge] = np.linspace(0, 1, edge)
    taper[-edge:] = np.linspace(1, 0, edge)
    high = np.fft.rfft(roms * taper, axis=1)
    high[:, np.fft.rfftfreq(roms.shape[1], 1 / rate) < ONSET_HZ] = 0
    env = np.sqrt(np.convolve((np.fft.irfft(high, roms.shape[1], axis=1) ** 2).mean(axis=0), np.ones(10) / 10, mode="same"))
    onset = int(np.argmax(env > 0.2 * env.max()))
    print(f"  onset {onset / rate * 1000 - LEAD * 1000:+.2f} ms from the plan; shift {shift:.4f} s", flush=True)
    sides = [(onset + int(a * rate / 1000), onset + int(b * rate / 1000)) for a, b in WINDOWS]

    pairs = PairMatch(roms, sides, rate) if args.pairwise else None

    def near(s, skip=None):
        if pairs is not None:
            return pairs.near(s, skip)
        out = []
        for i, j in sides:
            e = ((roms[:, i:j] - s[i:j]) ** 2).mean(axis=1) / (roms[:, i:j] ** 2).mean(axis=1)
            if skip is not None:
                e[skip] = np.inf
            out.append(10 * float(np.log10(e.min() + 1e-12)))
        return out

    own = np.array([near(r, i) for i, r in enumerate(roms)])
    heads = " ".join(f"{a:g}-{b:g}ms" for a, b in WINDOWS)
    print(f"  {len(roms)} target notes; share that has a partner within {HIT:g} dB at {heads}: " + " ".join(f"{np.mean(own[:, w] < HIT):.0%}" for w in range(len(WINDOWS)))
          + "; median " + " ".join(f"{v:.1f}" for v in np.median(own, axis=0)))
    rows = {}
    for v, s in cuts:
        if v >= 0:
            rows.setdefault(v, []).append(near(s))
    score = {v: np.median(np.array(r), axis=0) for v, r in rows.items()}
    order = sorted(score, key=lambda v: score[v][0] + score[v][1])
    hits = [v for v in order if score[v][0] < HIT and score[v][1] < HIT]
    for v in order[:args.shown]:
        print(f"    {moves[v]}: " + " ".join(f"{o:6.1f}" for o in score[v]))
    print(f"  hits (both {WINDOWS[0]} and {WINDOWS[1]}): {[moves[v] for v in hits] or 'none'}")
    if args.json:
        Path(args.json).write_text(json.dumps({"patch": args.patch, "moves": moves, "score": {str(v): list(map(float, s)) for v, s in score.items()},
                                               "hits": hits}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
