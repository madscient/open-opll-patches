"""深いキャリアの SL を、SL だけを替えた写しと内蔵音色を並べて決める。

    py estimate/slcheck.py --values V.json --patch K --port P --device N --out REC.wav [--hold 1.6] [--sls 13,14,15] [--blocks 6,7] [--repeat 8]
        [--truth SL] [--seed 1] [--reuse-only] [--json OUT]

SL が 13 以上の段では、キャリアの線が音の頭より 30〜50dB 下にあり、録音の雑音（RE1 で 30〜36dB 下）に埋もれる。1 段の違いはさらに小さく（45〜65dB 下）、voicefit.py の check も、
pairdiff.py の対の比べ（雑音 −37〜−45dB）も気づかない。ここでは波形の差でなく、キャリアの周波数の線だけを、音ごとの位相を揃えて平均して読む。雑音が線の幅の分だけになり、床より下の段が見える。

曲: 内蔵音色と、values の値の C.SL だけを --sls の値にしたユーザー音色（写し）を、ブロックごとに --repeat 音ずつ、乱数の順で鳴らす。TEST の b1 で LFO を止め、音の間は KILL の音で消す。
内蔵音色の音でもユーザー音色の 8 個のレジスタを書き、書き込みの並びを揃える。

読むもの: 離す直前の線の大きさ L（dBFS）と、離してからその半分（−6dB）に下がるまでの時間 T。離した後の速さは同じでも、残っている大きさが違うので T も SL で変わる。

判定: ブロックごとの L と T の差を、それぞれのばらつき（音を選び直した平均の標準偏差。内蔵と写しの両方）で割り、2 乗して足した距離 D を出す。同じ音なら自由度 2 × ブロックの数の
カイ 2 乗に従うので、1000 回に 1 回だけ超える値を線にする。線の内の写しが 1 つだけなら、その SL に決まる。次のどれかなら決めない。
- 写しの音を半分に分けて片方を内蔵の代わりにしたとき、自分の SL だけに合わない（その録音では見分けられない。--repeat を増やす）
- 離す前の 0.2 秒の間に線がまだ下がっている（SL に着いていない。--hold を延ばす）
- 線の内の写しが無い（SL のほかの欄が違うか、SL が --sls の外）か、2 つ以上ある

--truth SL は道具の確かめで、内蔵音色の代わりに、values の値の C.SL を SL にしたユーザー音色を的にする。
--json は、決まったときだけ、regimage.py apply の読む形で書く。apply は値のファイルと食い違う結果を書かないので、先に C.SL を候補の並び（[13, 14, 15] など）にしておく。
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
import hwcheck  # noqa: E402
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import pairdiff as pd  # noqa: E402
import regimage as ri  # noqa: E402
import voicefit as vf  # noqa: E402

AFTER = 0.20                          # 離してから次の音の枠まで（秒）
JITTER = 0.05                         # 枠ごとに足す乱数の間（秒）。台の電源の線の位相が、音の並びと揃わないように
WINDOW = 0.008                        # 線を読む窓の半分（秒）
T = np.arange(-0.20, 0.10, 0.001)     # 離す時刻から数えた、線を読む時刻（秒）
PRE, EARLY = (T > -0.09) & (T < -0.012), (T > -0.19) & (T < -0.11)
SETTLED = 1.0                         # EARLY から PRE までに、これとばらつきの 4 倍のどちらよりも下がっていれば、SL に着いていない（dB）
FLOOR = np.array([0.1, 0.001])        # ばらつきの下限（L の dB、T の秒）。少ない音で偶然に小さく出たばらつきで割らないため
CHI2 = {2: 13.8, 4: 18.5, 6: 22.5, 8: 26.1, 10: 29.6, 12: 32.9, 14: 36.1, 16: 39.3}     # 0.1% の点


def song(voice, patch, hold, sls, blocks, repeat, seed=1, truth=None):
    """(曲, [(ブロック, 写しの SL か 0（的）, キーオン, 離す時刻)], [目印のキーオン])。時刻は曲の頭からの秒"""
    lo, hi = mf.FNUM & 0xFF, mf.FNUM >> 8
    kill, mark = op.encode(vf.KILL), op.encode(pd.MARK)
    rng = np.random.default_rng(seed)
    ev, plan, marks, t = [(0, 0x0F, 0x02), (0, 0x0E, 0x00)], [], [], mf.HW_LEAD

    def at(s):
        return round((t + s) * mf.R)

    for _ in range(pd.MARKS):
        ev += [(at(0), r, v) for r, v in enumerate(mark)] + [(at(0), 0x10, lo), (at(0), 0x20, (7 << 1) | hi), (at(0), 0x30, 0x00)]
        ev += [(at(pd.KEY), 0x20, 0x10 | (7 << 1) | hi), (at(pd.KEY + 0.03), 0x20, (7 << 1) | hi)]
        marks.append(at(pd.KEY) / mf.R)
        t += 0.15
    for _ in range(repeat):
        cells = [(b, s) for b in blocks for s in (0, *sls)]
        for i in rng.permutation(len(cells)):
            b, sl = cells[i]
            rom = not sl and truth is None
            # 内蔵音色の音では、ここに書く SL は鳴らない。values の値でなく決まった値にして、値を直した後も同じ曲として録音を読めるようにする
            regs = op.encode(dict(voice, **{"C.SL": sl or (sls[0] if rom else truth)}))
            ev += [(at(0), 0x30, 0x0F)] + [(at(0), r, v) for r, v in enumerate(kill)] + [(at(0), 0x10, lo), (at(0), 0x20, (7 << 1) | hi)]
            ev += [(at(pd.KILL_ON), 0x20, 0x10 | (7 << 1) | hi), (at(pd.KILL_OFF), 0x20, (7 << 1) | hi)]
            ev += [(at(pd.SETUP), r, v) for r, v in enumerate(regs)] + [(at(pd.SETUP), 0x20, (b << 1) | hi), (at(pd.SETUP), 0x30, patch << 4 if rom else 0x00)]
            ev += [(at(pd.KEY), 0x20, 0x10 | (b << 1) | hi), (at(pd.KEY + hold), 0x20, (b << 1) | hi)]
            plan.append((b, sl, at(pd.KEY) / mf.R, at(pd.KEY + hold) / mf.R))
            t += pd.KEY + hold + AFTER + float(rng.random()) * JITTER
    return mf.write_events(ev + [(round((t + 0.1) * mf.R), 0x0F, 0x00)], t + 0.2), plan, marks


def offset_of(x, rate, marks):
    """録音の始まりの遅れ（秒）。目印の音の間だけ大きく、その直前が静かになる所"""
    n = int(rate * 0.001)
    e = np.sqrt((x[:len(x) // n * n].reshape(-1, n) ** 2).mean(axis=1))
    best = (-1e9, 0.0)
    for s in np.arange(-0.1, 1.8, 0.001):
        i = [int((s + m) * 1000) for m in marks]
        if i[0] >= 25:
            best = max(best, (sum(e[j + 2:j + 28].mean() - e[j - 25:j - 2].mean() for j in i), s))
    return best[1]


def curves(x, rate, plan, marks, carrier_mult):
    """{(ブロック, SL): [音ごとの、離す時刻のまわりの線（複素数。位相は音の頭で揃えてある）]}"""
    off = offset_of(x, rate, marks)
    ratio = mf.RATIO[ri.MULT_SAME.get(carrier_mult, carrier_mult)]
    m, w = int(WINDOW * rate), int(rate * 0.001)
    h = np.hanning(2 * m)
    size = 1 << int(np.ceil(np.log2(2 * m + (T[-1] - T[0] + 0.01) * rate)))
    spectrum = np.fft.fft(h[::-1], size)
    out = defaultdict(list)
    for b, sl, on, release in plan:
        f0 = mf.FNUM * hwcheck.CLOCK / 72 / 2 ** (19 - b) * ratio
        # 予定の時刻より前は見ない。前の音を消した跡を頭と取り違えるため
        a = int((off + on - 0.003) * rate)
        e = np.convolve(x[a:a + int(0.12 * rate)] ** 2, np.ones(w) / w, "same")
        onset = (a + np.flatnonzero(e > e.max() * 0.03)[0]) / rate

        def lines(times):
            """times（秒、昇順）を中心にした窓ごとの、キャリアの周波数の線"""
            at = (np.asarray(times) * rate).astype(int)
            i = np.arange(at[0] - m, at[-1] + m)
            y = x[i] * np.exp(-2j * np.pi * f0 * (i / rate - onset))
            return 2 * np.fft.ifft(np.fft.fft(y, size) * spectrum)[at - at[0] + 2 * m - 1] / h.sum()

        turn = np.exp(-1j * np.angle(lines([onset + 0.03])[0]))
        out[b, sl].append(lines(onset + release - on + T) * turn)
    return out


def level(notes, part=PRE):
    a = np.abs(np.mean(notes, axis=0))
    return float(20 * np.log10(np.sqrt(np.mean(a[part] ** 2)) + 1e-12))


def read(notes):
    """(L dBFS, T 秒)"""
    a = np.abs(np.mean(notes, axis=0))
    pre = np.sqrt(np.mean(a[PRE] ** 2))
    i = np.flatnonzero((T > -0.008) & (a < pre / 2))
    return np.array([20 * np.log10(pre + 1e-12), T[i[0]] if len(i) else T[-1]])


def spread(notes):
    """1 音あたりの L と T のばらつき。n 音の平均のばらつきは、これを √n で割った値"""
    notes, n = np.array(notes), len(notes)
    rng = np.random.default_rng(0)
    r = np.array([read(notes[rng.integers(0, n, n)]) for _ in range(200)])
    return r.std(axis=0) * np.sqrt(n * n / (n - 1))


def distance(target, copy, st, sc):
    """target・copy は {ブロック: 音の一覧}、st・sc は {ブロック: 1 音あたりのばらつき}"""
    d = 0.0
    for b in target:
        se = np.sqrt(st[b] ** 2 / len(target[b]) + sc[b] ** 2 / len(copy[b]) + FLOOR ** 2)
        d += float((((read(target[b]) - read(copy[b])) / se) ** 2).sum())
    return d


def judge(z, sls, blocks, log=print):
    """(決まった SL か None, {SL: D})"""
    line = CHI2[2 * len(blocks)]
    notes = {s: {b: z[b, s] for b in blocks} for s in (0, *sls)}
    sp = {s: {b: spread(z[b, s]) for b in blocks} for s in (0, *sls)}
    falling = False
    for s in (0, *sls):
        text = []
        for b in blocks:
            (lv, t), e, n = read(notes[s][b]), sp[s][b], len(notes[s][b])
            fall = level(notes[s][b], EARLY) - lv
            down = fall > max(SETTLED, 4 * e[0] / n ** 0.5)
            falling |= down
            text.append(f"b{b} L {lv:6.2f} +- {e[0] / n ** 0.5:.2f} dB, T {1000 * t:5.1f} +- {1000 * e[1] / n ** 0.5:.1f} ms" + (f", still falling ({fall:.1f} dB)" if down else ""))
        log(f"    {'target' if not s else f'SL {s}':7s} " + "; ".join(text))
    apart = True
    for s in sls:
        for half in (0, 1):
            t = {b: notes[s][b][half::2] for b in blocks}
            d = {q: distance(t, {b: notes[q][b][1 - half::2] if q == s else notes[q][b] for b in blocks}, sp[s], sp[q]) for q in sls}
            if [q for q in sls if d[q] <= line] != [s]:
                apart = False
                log(f"    half {half + 1} of the SL {s} copies does not match SL {s} alone: " + ", ".join(f"SL {q} D {d[q]:.1f}" for q in sls))
    d = {q: distance(notes[0], notes[q], sp[0], sp[q]) for q in sls}
    near = [q for q in sls if d[q] <= line]
    log("    target: " + ", ".join(f"SL {q} D {d[q]:.1f}" for q in sls) + f" (line {line})")
    if falling:
        log("    not decided: the line is still falling before the release; use a longer --hold")
    elif not apart:
        log("    not decided: this recording cannot tell the copies apart; use a larger --repeat")
    elif len(near) != 1:
        log("    not decided: " + (f"more than one copy matches ({near})" if near else "no copy matches; another field is wrong, or the SL is outside --sls"))
    else:
        log(f"    C.SL = {near[0]}")
        return near[0], d
    return None, d


def main(argv=None):
    ap = argparse.ArgumentParser(description="深いキャリアの SL を、SL だけを替えた写しと並べて決める")
    ap.add_argument("--values", required=True)
    ap.add_argument("--patch", type=int, required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hold", type=float, default=1.6, help="押す秒数。いちばん深い写しが SL に着く長さにする")
    ap.add_argument("--sls", default="13,14,15")
    ap.add_argument("--blocks", default="6,7")
    ap.add_argument("--repeat", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--truth", type=int, metavar="SL", help="内蔵音色の代わりに、C.SL をこの値にしたユーザー音色を的にする")
    ap.add_argument("--reuse-only", action="store_true", help="録ってある録音を読み直すだけ")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    mf.REUSE_ONLY = args.reuse_only
    sls, blocks = [int(v) for v in args.sls.split(",")], [int(v) for v in args.blocks.split(",")]
    voice = vf.base_voice(json.loads(Path(args.values).read_text(encoding="utf-8")), args.patch)
    s, plan, marks = song(voice, args.patch, args.hold, sls, blocks, args.repeat, args.seed, args.truth)
    print(f"patch {args.patch}; {args.port}; {len(plan)} notes, {s.time / mf.R:.0f} s", flush=True)
    mf.record_if_needed(s, Path(args.out), args.port, args.device)
    rate, x = hwcheck.read_wav(args.out)
    found, d = judge(curves(np.asarray(x, dtype=np.float64), rate, plan, marks, voice["C.ML"]), sls, blocks)
    if found is not None and args.json:
        Path(args.json).write_text(json.dumps({"patch": args.patch, "names": ["C.SL"], "ok": [[found]], "distance": d}), encoding="utf-8")
    return 0 if found is not None else 1


if __name__ == "__main__":
    sys.exit(main())
