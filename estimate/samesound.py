"""「同じに聞こえる値」の組を、全部の高さと長さで見直す。

    py estimate/samesound.py map --values V.json --patch K[,K...] --out DIR [--workers 4]
    py estimate/samesound.py record --length S|L --port P --device N --out ROM.wav [--patch 1,2,...] [--notes N]

map は、values の値のまわりで、1 つの演算子のエンベロープの欄を 2 つまで動かした値と、TL・KSL・FB を動かした値を、模型のユーザー音色で描き、今の値との差を出す。
8 つのチャンネルに 8 つのブロック（0〜7）を割り当てて同時に鳴らし、混ぜた波形どうしの差を取るので、差が無ければどの高さでも同じ音になる。どの音も
エンベロープの刻みの同じ所から同じ時刻に書き込むので、値が同じ音を出すなら波形は標本ごとに一致する。
差は区間ごとの電力の比（dB）の最大。分母は今の値の区間の電力で、山の区間より FLOOR_DB 以上小さい区間は、山の FLOOR_DB 下の電力で割る（録音の床より小さい
違いを数えないため）。短い音（S）で NEAR_DB より近い値だけを、中くらいの音（M）と長い音（L）で描き直す。
    py estimate/samesound.py score --values V.json --patch K --rom ROM.wav [--voice FIELD=V,... ...] [--steps] [--offsets 12] [--json OUT]

score は、values の値と、その "ties" の全部の組（--voice があればそれ、--steps なら 1 欄を 1 段ずらした値も）を模型で 1 つの高さずつ描き、録音の内蔵音色と比べる。
エンベロープの刻みのどこでキーオンが当たるかは分からないので、--offsets 通りの位置で描いて最も近いものを取る。点は区間ごとの差（dB）の平均を、高さごとに出したもの。
record は、内蔵音色を 1 音ずつ、8 つの高さで鳴らして録る。LFO は TEST の b1 で止める。
map と score で模型に描かせるのはユーザー音色だけ。
    py estimate/samesound.py exact --values V.json --patch K[,K...] --out DIR [--chip VRC7]

exact は、推定の相手が模型の描画であるチップ（VRC7）のためのもので、模型に内蔵音色も描かせ、values の値のユーザー音色と標本ごとに比べる。
"""
import argparse
import functools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for d in (HERE, ROOT / "analysis", ROOT / "harness"):
    sys.path.insert(0, str(d))
import modelhead as mh  # noqa: E402
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import regimage as ri  # noqa: E402
import voicefit as vf  # noqa: E402

BLOCKS = range(8)
FLOOR_DB = -35.0
NEAR_DB = -12.0
SAME_DB = -60.0                      # 模型どうしの差がこれより小さければ同じ音とみなす（前の音の残りが -65dB で混じることがある）
PRE = 0.004                          # 比べる波形は、キーオンのこの秒数前から
SLACK = 144                          # 録音と描画のずれを探す幅（標本。±3ms）
KEY = 0.020                          # 1 音の枠の頭から、最初のチャンネルのキーオンまで（秒）
# 長さ: (枠がエンベロープの周期の何倍か, 押す長さ, 区間の境目（キーオンから秒）)。最後の 2 つは離した後
LENGTHS = {"S": (1, 0.22, (0, 0.002, 0.006, 0.02, 0.06, 0.22, 0.25, 0.30)),
           "M": (3, 0.60, (0, 0.06, 0.2, 0.4, 0.6, 0.65, 0.75, 0.95)),
           "L": (6, 1.6, (0, 0.4, 0.8, 1.2, 1.6, 1.65, 1.9))}
# 実チップの録り方。長さ: (高さ, 同じ音の数, 枠がエンベロープの周期の何倍か)
TAKES = {"S": (tuple(range(8)), 5, 2), "L": ((1, 3, 5, 7), 3, 7)}
KILL_ON, KILL_OFF, SETUP, ROM_KEY = 0.005, 0.035, 0.06, 0.12      # 実チップの 1 音の枠の頭から（秒）


# 最も遅い速さ（1〜3）の増え方の模様は EG_TICK の 4 倍で一巡する。並びの位置が 4 で割って同じ音どうしを比べる。初めの 4 音は捨てる
# （チップを初期化した直後の音は、帰還の強い音色で波形が変わる）
PLACES = 4


def near_values(base):
    """base のまわりの値（base から替えた欄だけの dict）"""
    out = {}

    def add(**kw):
        d = {k.replace("_", "."): v for k, v in kw.items() if base[k.replace("_", ".")] != v}
        if d:
            out[tuple(sorted(d.items()))] = d
    for o in "MC":
        n = {f: f"{o}_{f}" for f in ("AR", "DR", "SL", "RR", "EG", "KR")}
        r = range(16)
        for a in r:
            for b in r:
                add(**{n["AR"]: a, n["DR"]: b})
                add(**{n["DR"]: a, n["SL"]: b})
                add(**{n["SL"]: a, n["RR"]: b})
                add(**{n["DR"]: a, n["RR"]: b})
            for k in (0, 1):
                add(**{n["AR"]: a, n["KR"]: k})
                add(**{n["DR"]: a, n["KR"]: k})
                add(**{n["RR"]: a, n["KR"]: k})
                add(**{n["RR"]: a, n["EG"]: k})
                add(**{n["SL"]: a, n["EG"]: k})
    for tl in range(max(0, base["M.TL"] - 3), min(63, base["M.TL"] + 3) + 1):
        for k in range(4):
            add(M_TL=tl, M_KSL=k)
        for fb in range(8):
            add(M_TL=tl, M_FB=fb)
    for k in range(4):
        add(C_KSL=k)
    return list(out.values())


def render(voices, length, chip_name="OPLLP", blocks=tuple(BLOCKS)):
    """voices を blocks の高さで同時に鳴らした波形（音色 × 標本、キーオンから）と標本化周波数。voices の項が数なら、その番号の内蔵音色を鳴らす
    （相手が模型の描画であるチップだけで使う）"""
    from fmengine import FmEngine
    ticks, hold, edges = LENGTHS[length]
    lo, hi = mf.FNUM & 0xFF, mf.FNUM >> 8
    kill = op.encode(vf.KILL)
    out = []
    with FmEngine(str(mh.ENGINE), mh.CHIP_RATE) as eng:
        chip = eng.add_chip(chip_name, mh.CLOCK)
        rate = eng.sample_rate
        done = 0
        buf = []

        def run(to):
            nonlocal done
            if to > done:
                buf.append(np.array(eng.generate(to - done)[0], dtype=np.float32))
                done = to

        def w(r, v):
            eng.write(chip, r, v)
        channels = range(len(blocks))
        w(0x0F, 0x02)
        w(0x0E, 0x00)
        for c in channels:
            w(0x10 + c, lo)
        for n, v in enumerate(voices):
            t = 64 + n * ticks * vf.EG_TICK
            run(t)
            for i, b in enumerate(kill):
                w(i, b)
            for c in channels:
                w(0x30 + c, 0x00)
            for c in channels:
                w(0x20 + c, 0x10 | (7 << 1) | hi)
            run(t + int(0.011 * rate))
            for c in channels:
                w(0x20 + c, (7 << 1) | hi)
            run(t + int(0.013 * rate))
            rom = isinstance(v, int)
            for i, b in enumerate(kill if rom else op.encode(v)):
                w(i, b)
            for c in channels:
                w(0x30 + c, v << 4 if rom else 0x00)
            for c, block in zip(channels, blocks):
                w(0x20 + c, (block << 1) | hi)
            on = t + int(KEY * rate)
            run(on)
            for c, block in zip(channels, blocks):
                w(0x20 + c, 0x10 | (block << 1) | hi)
            run(on + int(hold * rate))
            for c, block in zip(channels, blocks):
                w(0x20 + c, (block << 1) | hi)
            run(on + int(edges[-1] * rate))
            x = np.concatenate(buf)
            out.append(x[-int(edges[-1] * rate):])
            buf = []
    return np.array(out), rate


def rom_song(patches, length, notes=None):
    """内蔵音色を ch0 で、KILL の音を挟みながら鳴らす。(曲, [(番号, ブロック, 予定のキーオン)])"""
    blocks, count, ticks = TAKES[length]
    hold = LENGTHS[length][1]
    lo, hi = mf.FNUM & 0xFF, mf.FNUM >> 8
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x00)] + [(0, i, v) for i, v in enumerate(op.encode(vf.KILL))]
    plan = []
    for k, b in [(k, b) for _ in range(notes or count) for k in patches for b in blocks]:
        t = mf.HW_LEAD + len(plan) * ticks * vf.EG_TICK / mf.RATE
        at = lambda s: round((t + s) * mf.R)     # noqa: E731,B023
        ev += [(at(0), 0x30, 0x0F), (at(0), 0x10, lo), (at(0), 0x20, (7 << 1) | hi), (at(KILL_ON), 0x20, 0x10 | (7 << 1) | hi), (at(KILL_OFF), 0x20, (7 << 1) | hi)]
        ev += [(at(SETUP), 0x20, (b << 1) | hi), (at(SETUP), 0x30, k << 4), (at(ROM_KEY), 0x20, 0x10 | (b << 1) | hi), (at(ROM_KEY + hold), 0x20, (b << 1) | hi)]
        plan.append((k, b, at(ROM_KEY) / mf.R))
    end = plan[-1][2] + LENGTHS[length][2][-1] + 0.2
    return mf.write_events(ev + [(round(end * mf.R), 0x0F, 0x00)], end), plan


def render_at(voices, block, length, offsets, seed=0):
    """voices をそれぞれ offsets 通りのエンベロープの位置で、1 つの高さで描く。録音の経路のコンデンサを掛け、mh.RATE に揃えた（音色 × 位置 × 標本。キーオンの PRE 秒前から）"""
    from fmengine import FmEngine
    _, hold, edges = LENGTHS[length]
    rng = np.random.default_rng(seed)
    places = np.sort(rng.integers(0, vf.EG_TICK, size=offsets))         # どの音色も同じ位置で比べる。並べておくと、次の位置まで 1 周期で足りる
    lo, hi = mf.FNUM & 0xFF, mf.FNUM >> 8
    kill = op.encode(vf.KILL)
    key = (block << 1) | hi
    rows = []
    with FmEngine(str(mh.ENGINE), mh.CHIP_RATE) as eng:
        chip = eng.add_chip("OPLLP", mh.CLOCK)
        rate = eng.sample_rate
        done, buf = 0, []

        def run(to):
            nonlocal done
            if to > done:
                buf.append(np.array(eng.generate(to - done)[0], dtype=np.float32))
                done = to

        def w(r, v):
            eng.write(chip, r, v)
        w(0x0F, 0x02)
        w(0x0E, 0x00)
        w(0x10, lo)
        w(0x30, 0x00)
        total = int((KEY + edges[-1]) * rate)
        ticks = 1 + (total + 400) // vf.EG_TICK
        cycle = 0
        for v in voices:
            for place in places:
                t = 64 + cycle * vf.EG_TICK + int(place)
                cycle += ticks
                run(t)
                for i, b in enumerate(kill):
                    w(i, b)
                w(0x20, 0x10 | (7 << 1) | hi)
                run(t + int(0.012 * rate))
                w(0x20, (7 << 1) | hi)
                run(t + int(0.014 * rate))
                for i, b in enumerate(op.encode(v)):
                    w(i, b)
                w(0x20, key)
                on = t + int(KEY * rate)
                run(on)
                w(0x20, 0x10 | key)
                run(on + int(hold * rate))
                w(0x20, key)
                run(t + total)
                x = np.concatenate(buf)
                a = len(x) - int(edges[-1] * rate) - int(PRE * rate)
                rows.append(x[a:].copy())
                buf = []
            cycle += 1
    m = min(len(r) for r in rows)
    y = np.array([r[:m] for r in rows], dtype=np.float64)
    y = y - y[:, :int(PRE * rate * 0.7)].mean(axis=1, keepdims=True)
    for c in mh.COUPLING:
        y = onepole(y, np.exp(-2 * np.pi * c / rate))
    return mh.resample(y, rate).reshape(len(voices), offsets, -1)


def onepole(y, k):
    """1 次の高域通過を、行ごとに FFT で掛ける（後ろに十分な 0 を足す）"""
    n = 1 << int(np.ceil(np.log2(y.shape[1] + 8000)))
    h = -(1 - k) * k ** np.arange(8000)
    h[0] += 1
    return np.fft.irfft(np.fft.rfft(y, n, axis=1) * np.fft.rfft(h, n), n, axis=1)[:, :y.shape[1]]


@functools.lru_cache(maxsize=2)
def load_take(wav, length):
    """record の録音。(波形, 録音の遅れ, 遅れて送った音を除いた plan)"""
    wav = Path(wav)
    plan = [tuple(p) for p in json.loads(wav.with_suffix(".notes.json").read_text(encoding="utf-8"))]
    late = wav.with_suffix(".late.json")
    if late.exists():
        bad = np.array([t for t, ms in json.loads(late.read_text(encoding="utf-8")) if ms > vf.LATE_KEY] or [-1.0])
        hold = LENGTHS[length][1]
        plan = [p for p in plan if min(np.abs(bad - p[2]).min(), np.abs(bad - p[2] - hold).min()) > 1e-3]
    x = mh.read_chip(wav)
    rate = mh.RATE
    total = np.concatenate([[0.0], np.cumsum(vf.highpass(x, rate) ** 2)])
    T = np.array([t for _, _, t in plan])

    def g(q):
        return total[((T + q) * rate).astype(int)]
    s = max(mf.shift_range(wav), key=lambda q: np.median(np.log(g(q + 0.003) - g(q) + 1e-9) - np.log(g(q) - g(q - 0.003) + 1e-9)))
    return x, s, plan


def rom_notes(wav, patch, length):
    """record の録音から {高さ: 音 × 標本}（キーオンの PRE 秒前から。mh.RATE）"""
    x, s, plan = load_take(str(wav), length)
    rate = mh.RATE
    out = {}
    n = int((LENGTHS[length][2][-1] + PRE) * rate)
    for k, b, t in plan:
        if k == patch:
            i = int(round((t + s - PRE) * rate))
            q = x[i:i + n]
            out.setdefault(b, []).append(q - q[:int(PRE * rate * 0.5)].mean())
    return {b: np.array(v) for b, v in sorted(out.items())}


def match(args):
    """1 つの高さで、録音の音ごとに、各候補の最も近い描画との区間ごとの差（dB）。(候補 × 音 × 区間)、最も合う大きさの比（候補 × 音）"""
    voices, block, length, offsets, notes, gain = args
    m = render_at(voices, block, length, offsets, seed=block)
    rate = mh.RATE
    edges = [int((PRE + e) * rate) for e in LENGTHS[length][2]]
    N = min(m.shape[2], notes.shape[1])
    flat = m[:, :, :N].reshape(-1, N)
    nfft, up = 1 << int(np.ceil(np.log2(N + 2 * SLACK + 64))), 8
    F = np.fft.rfft(flat, nfft, axis=1)
    f = np.fft.rfftfreq(nfft)
    out = np.zeros((len(voices), len(notes), len(edges) - 1))
    gains = np.zeros((len(voices), len(notes)))
    for j, c in enumerate(notes):
        c = c[:N]
        C = np.fft.rfft(c, nfft)
        X = np.conj(F) * C
        cc = np.fft.irfft(X, nfft, axis=1)
        near = np.concatenate([np.arange(0, SLACK + 1), np.arange(-SLACK, 0)])
        k = near[np.argmax(cc[:, near], axis=1)]
        # 標本より細かいずれは、山のまわりの 3 点の放物線で
        a, b, d = (cc[np.arange(len(k)), (k + q) % nfft] for q in (-1, 0, 1))
        k = k + 0.5 * (a - d) / (a - 2 * b + d + 1e-30)
        al = np.fft.irfft(F * np.exp(-2j * np.pi * f[None, :] * k[:, None]), nfft, axis=1)[:, :N]
        ref = np.array([np.mean(c[p:q] ** 2) for p, q in zip(edges, edges[1:])])
        ref = np.maximum(ref, ref.max() * 10 ** (FLOOR_DB / 10))
        e = np.array([np.mean((c[p:q] - gain * al[:, p:q]) ** 2, axis=1) for p, q in zip(edges, edges[1:])]).T / ref
        e = 10 * np.log10(e + 1e-9).reshape(len(voices), offsets, -1)
        best = np.argmin(e.mean(axis=2), axis=1)
        out[:, j] = e[np.arange(len(voices)), best]
        z = al.reshape(len(voices), offsets, -1)[np.arange(len(voices)), best]
        gains[:, j] = (z * c).sum(axis=1) / (z * z).sum(axis=1)
    return out, gains


def tied(entry):
    """ties の組を全部つないだ値の組（今の値から替えた欄だけ）"""
    names, rows = ri.join([(n, [tuple(c) for c in ok]) for n, ok in entry.get("ties", [])]) if entry.get("ties") else ([], [[]])
    return [dict(zip(names, r)) for r in rows]


def compare(args):
    base, moves, length, *rest = args
    target, chip, blocks = rest or (base, "OPLLP", tuple(BLOCKS))
    y, rate = render([target] * (2 * PLACES) + [dict(base, **m) for m in moves], length, chip, blocks)
    y = y[PLACES:].astype(np.float64)
    e = [int(q * rate) for q in LENGTHS[length][2]]
    ref = np.array([np.mean(y[0, a:b] ** 2) for a, b in zip(e, e[1:])])
    ref = np.maximum(ref, ref.max() * 10 ** (FLOOR_DB / 10))
    out = []
    for n, q in enumerate(y[PLACES:]):
        d = np.array([np.mean((q[a:b] - y[n % PLACES, a:b]) ** 2) for a, b in zip(e, e[1:])]) / ref
        out.append([float(v) for v in 10 * np.log10(d + 1e-12)])
    return out


def differences(base, moves, length, pool, batch, *rest):
    jobs = [(base, moves[i:i + batch], length, *rest) for i in range(0, len(moves), batch)]
    return [r for part in pool.map(compare, jobs) for r in part]


def plain(v):
    """音で区別できない組の中で最も小さい値。キャリアの (EGT 1, RR 7) と (EGT 0, RR 0) は、キーを離す瞬間が段の替わり目に重なると 1 刻みだけ違うことがあるが、同じ組とみなす"""
    v = dict(v)
    if v["M.EG"] == 1:
        v["M.EG"] = v["M.RR"] = 0
    if v["C.EG"] == 1 and v["C.RR"] == 7:
        v["C.EG"] = v["C.RR"] = 0
    return ri.smallest(v)[0]


def identical(target, chip, base, workers):
    """base のまわりで、target（番号なら模型の内蔵音色）とビット単位で同じになる値の並びと、base の差（dB）"""
    moves = [{}] + near_values(base)
    worst = np.full(len(moves), -999.0)
    alive = list(range(len(moves)))
    sides = [tuple(range(6)), tuple(range(2, 8))] if chip == "VRC7" else [tuple(BLOCKS)]
    with ProcessPoolExecutor(workers) as pool:
        for length, batch in (("S", 60), ("M", 30), ("L", 15)):
            for blocks in sides:
                d = differences(base, [moves[i] for i in alive], length, pool, batch, target, chip, blocks)
                for i, r in zip(alive, d):
                    worst[i] = max(worst[i], max(r))
                alive = [i for i in alive if i == 0 or worst[i] < SAME_DB]
    return [dict(base, **moves[i]) for i in alive if worst[i] < SAME_DB], float(worst[0])


def walk(target, chip, base, workers, log):
    """base に一致が無いとき、差の小さい値へ移りながら、ビット単位で合う値の近くまで歩く"""
    sides = [tuple(range(6)), tuple(range(2, 8))] if chip == "VRC7" else [tuple(BLOCKS)]
    with ProcessPoolExecutor(workers) as pool:
        for _ in range(6):
            moves = [{}] + near_values(base)
            d = np.zeros(len(moves))
            for length, batch in (("S", 60), ("M", 30)):
                # 長い音は、短い音で近かったものだけ
                pick = np.arange(len(moves)) if length == "S" else np.argsort(d)[:200]
                part = np.full(len(moves), 0.0 if length == "S" else 60.0)
                for blocks in sides:
                    r = differences(base, [moves[i] for i in pick], length, pool, batch, target, chip, blocks)
                    part[pick] = np.maximum(part[pick] if blocks != sides[0] else -999.0, [np.mean(np.maximum(q, -60)) for q in r])
                d = part if length == "S" else np.where(part < 50, np.maximum(d, part), 60.0)
            i = int(np.argmin(d))
            log(f"      {d[0]:.1f} dB -> {d[i]:.1f} dB  {moves[i]}")
            if i == 0 or d[i] >= d[0] - 0.1:
                return base
            base = plain(dict(base, **moves[i]))
            if d[i] <= -59.9:
                return base
    return base


def exact(args, values):
    """相手が模型の描画であるチップ（VRC7）の、内蔵音色とビット単位で同じになる値のうち、8 バイトが最も小さいもの"""
    for k in args.patch.split(","):
        t = time.time()
        now, _ = ri.smallest(values[k])
        base, seen = now, []
        for turn in range(6):
            for attempt in range(3):
                try:
                    same, own = identical(int(k), args.chip, base, args.workers)
                    break
                except BrokenProcessPool:          # 描く子のプロセスが落ちることがある（原因は見ていない）
                    if attempt == 2:
                        raise
            if not same and turn == 0:
                base = walk(int(k), args.chip, base, args.workers, lambda q: print(q, flush=True))
                continue
            seen += [v for v in same if v not in seen]
            best = min([plain(v) for v in seen], key=op.encode, default=None)
            if best is None or op.encode(best) >= op.encode(plain(base)):
                break
            base = best
        change = {n: (now[n], best[n]) for n in op.FIELDS if best[n] != now[n]} if best else None
        print(f"{k:>2s}: {len(seen)} bit-identical values; " + ("no match" if best is None else f"smallest {' '.join(f'{b:02X}' for b in op.encode(best))}"
              + (f"  changed from {change}" if change else "  as it is")) + f" ({time.time() - t:.0f} s)", flush=True)
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / f"exact_{Path(args.values).stem}_{k}.json").write_text(json.dumps({"now": now, "best": best, "same": seen}), encoding="utf-8")
    return 0


def score(args, values):
    entry = values[args.patch]
    base, _ = ri.smallest(entry)
    if args.voice:
        moves = [{n: int(v) for n, v in (p.split("=") for p in t.split(",") if p)} for t in args.voice]
    else:
        moves = tied(entry)
    moves = [{}] + [{n: v for n, v in m.items() if base[n] != v} for m in moves]
    if args.steps:
        for o in "MC":
            for f, top in (("AR", 15), ("DR", 15), ("SL", 15), ("RR", 15), ("EG", 1), ("KR", 1), ("KSL", 3)) + ((("TL", 63), ("FB", 7), ("DM", 1)) if o == "M" else (("DC", 1),)):
                n = f"{o}.{f}"
                moves += [{n: v} for v in (base[n] - 1, base[n] + 1) if 0 <= v <= top]
    moves = [dict(q) for q in dict.fromkeys(tuple(sorted(m.items())) for m in moves)]
    notes = rom_notes(args.rom, int(args.patch), args.length)
    with ProcessPoolExecutor(args.workers) as pool:
        res = list(pool.map(match, [([dict(base, **m) for m in moves], b, args.length, args.offsets, q, args.gain) for b, q in notes.items()]))
    # 候補 × 高さ（音の中央値、区間の平均）
    table = np.array([np.median(r[0].mean(axis=2), axis=1) for r in res]).T
    mean = table.mean(axis=1)
    gain = np.median([np.median(r[1][0]) for r in res])
    print(f"{Path(args.values).stem} {args.patch} {args.length}: gain of the best fit {gain:.3f}; mean, then blocks {list(notes)} [dB]")
    order = np.argsort(mean)
    for i in list(order[:args.shown]) + ([0] if 0 not in order[:args.shown] else []):
        print(f"  {mean[i]:6.2f}  " + " ".join(f"{v:6.1f}" for v in table[i]) + ("  now" if i == 0 else "  ") + " ".join(f" {n}={v}" for n, v in moves[i].items()))
    if args.json:
        Path(args.json).write_text(json.dumps({"moves": moves, "blocks": list(notes), "table": table.tolist(), "gain": float(gain),
                                               "segments": [np.median(r[0], axis=1).tolist() for r in res]}), encoding="utf-8")
    return 0


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="同じに聞こえる値の組を、全部の高さと長さで見直す")
    ap.add_argument("cmd", choices=["map", "record", "score", "exact"])
    ap.add_argument("--chip", default="VRC7", help="exact で、内蔵音色を描かせる模型のチップ。相手が模型の描画であるチップ（VRC7）だけ")
    ap.add_argument("--rom", help="record の録音。長さは名前の .notes.json でなく --length で渡す")
    ap.add_argument("--voice", action="append", default=[], metavar="FIELD=V,...")
    ap.add_argument("--steps", action="store_true", help="1 欄を 1 段ずらした値も比べる")
    ap.add_argument("--offsets", type=int, default=12)
    ap.add_argument("--gain", type=float, default=mh.PAIR_GAIN)
    ap.add_argument("--shown", type=int, default=20)
    ap.add_argument("--json")
    ap.add_argument("--values")
    ap.add_argument("--patch", default=",".join(str(k) for k in range(1, 16)))
    ap.add_argument("--port")
    ap.add_argument("--device")
    ap.add_argument("--length", choices=list(TAKES), default="S")
    ap.add_argument("--notes", type=int)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.cmd == "record":
        sg, plan = rom_song([int(k) for k in args.patch.split(",")], args.length, args.notes)
        wav = Path(args.out)
        wav.parent.mkdir(parents=True, exist_ok=True)
        wav.with_suffix(".notes.json").write_text(json.dumps(plan), encoding="utf-8")
        mf.record_if_needed(sg, wav, args.port, args.device)
        print(f"{wav}: {len(plan)} notes, {sg.time / mf.R:.0f} s")
        return 0
    values = json.loads(Path(args.values).read_text(encoding="utf-8"))
    if args.cmd == "score":
        return score(args, values)
    if args.cmd == "exact":
        return exact(args, values)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for k in args.patch.split(","):
            t = time.time()
            base, _ = ri.smallest(values[k])
            moves = near_values(base)
            rows = [{"move": m, "S": d} for m, d in zip(moves, differences(base, moves, "S", pool, 60))]
            near = [r for r in rows if max(r["S"]) < NEAR_DB]
            for length, batch in (("M", 30), ("L", 15)):
                for r, d in zip(near, differences(base, [r["move"] for r in near], length, pool, batch)):
                    r[length] = d
                near = [r for r in near if max(r[length]) < NEAR_DB]
            worst = [max(max(r[q]) for q in LENGTHS) for r in near]
            (out / f"{Path(args.values).stem}_{k}.json").write_text(json.dumps({"base": base, "near": near, "tried": len(rows)}), encoding="utf-8")
            print(f"{Path(args.values).stem} {k}: {len(rows)} values, {len(near)} near (S < {NEAR_DB:g} dB), same within -40 dB {sum(w < -40 for w in worst)}, "
                  f"bit-identical {sum(w < -110 for w in worst)} ({time.time() - t:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
