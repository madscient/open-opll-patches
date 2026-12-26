"""内蔵音色とその写し（推定した 8 バイトのユーザー音色）を交互に鳴らし、キーオンの後の頭の立ち上がりを並べる。

    py analysis/headprobe.py run --values V.json --patch K --port P --device N --out REC.wav [--set FIELD=V,...] [--sweep FIELD=RANGE ...]
        [--blocks 2,4] [--repeat 20] [--rom-repeat 20] [--hold 0.15] [--json OUT]

--sweep は voicefit と同じ形で写しを何通りも作り、写しごとに頭の波形の差を並べる（--repeat は写し 1 通りあたりの音の数）。

voicefit の確かめで、頭の 3〜10ms だけが写しと合わない音色（YMF281 の 14・12、YM2423 の 12）を見るための形。曲は voicefit と同じ
（音ごとに KILL で前の音を消し、キーオンを EG の刻みにそろえ、TEST の b1 で LFO を止める）。音ごとに、大きさ（ENV_MS の窓の実効値）が
SEARCH の頭から AFTER 秒までの山から THRESHOLDS dB 下に初めて届く時刻を、予定のキーオンから測る（頭の後に下がる音色があるので、持続の大きさでなく山を基準にする）。
録音と曲の時刻の合わせ（find_shift）は数 ms ずれることがある（YMF281 の 14 で 4ms）ので、窓はキーオンの BEFORE 秒前から取る。ずれは内蔵音色と写しで同じなので、
比べるには差し支えない。キーオンの前（PRE）の大きさと、立ち上がり（山の −20dB に届いた時刻）から AT_MS の各時刻の大きさ（LEVEL_MS の窓の実効値）も、山からの dB で出す。
内蔵音色と写しで、その散らばりを並べる。書き込みは 15% ほどが 5〜30ms 遅れるので、中央値と 10・90% 点で見る。
頭の波形の差: 音ごとに −30dB の立ち上がりで揃えた頭（立ち上がりの HEAD_BEFORE 秒前から HEADS_MS の各長さ）の波形を取り、写しの音ごとに最も近い内蔵音色の音との差の電力を、その内蔵音色の音の電力で割る（dB）。
内蔵音色の音ごとに、ほかの内蔵音色の音との同じ差を取り、その中央値を限界とする。voicefit の頭の区間は波形の相互相関で揃えるので、頭だけが違う音色では
揃え方そのものがずれる（YMF281 の 14 で、内蔵音色の音だけが 2.2ms ずれた位置で揃った）。立ち上がりで揃えればその影響を受けない。
--onset-db は、揃える立ち上がりの高さを替える。キーオンの前の大きさ（pre）が −30dB に近い録音（音の小さい音色や、床の高い台）では、−30dB は雑音を拾うので
−20 にする。
--hf-hz F は、波形の差の代わりに、F Hz より上だけを残した波形の ENV_FRAME_MS ごとの大きさ（dB）を立ち上がりから HF_MS 取り、写しと内蔵音色の
その差の 2 乗平均の平方根（dB）を比べる。帰還の強いモジュレータが頭で鳴る音色（YMF281 の 14）は、内蔵音色どうしでも波形が −4dB しか揃わないが、
高い帯域の大きさの移り方は揃う見込み（**未検証**）。山から HF_FLOOR dB より下は床として揃える。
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
sys.path.insert(0, str(ROOT / "estimate"))
sys.path.insert(0, str(ROOT / "harness"))
import hwcheck  # noqa: E402
import modfit as mf  # noqa: E402
import voicefit as vf  # noqa: E402

ENV_MS = 0.25
LEVEL_MS = 1.0
BEFORE, AFTER = 0.02, 0.04
PRE = (-0.02, -0.012)         # 予定のキーオンからの秒
SEARCH = -0.015
THRESHOLDS = (-30.0, -20.0, -6.0)
AT_MS = (1, 2, 3, 5, 10, 20)
HEAD_BEFORE = 0.0002
ENV_FRAME_MS = 0.25
HF_MS = 10
HF_FLOOR = 50.0
HEADS_MS = (3, 10)            # 速い AR は 3ms で分かれる。遅い AR（7〜12）は立ち上がりが 3ms より長く続くので 10ms も見る


def envelope(seg, rate, ms=ENV_MS):
    """ms の窓を中心に置いた実効値"""
    w = max(1, int(ms / 1000 * rate))
    c = np.concatenate([[0.0], np.cumsum(seg ** 2)])
    i = np.arange(len(seg))
    a, b = np.clip(i - w // 2, 0, len(seg)), np.clip(i + w - w // 2, 0, len(seg))
    return np.sqrt((c[b] - c[a]) / np.maximum(b - a, 1))


def onsets(x, rate, t):
    seg = vf.cut(x, rate, t - BEFORE, BEFORE + AFTER)
    env = envelope(seg, rate)
    level = envelope(seg, rate, LEVEL_MS)
    times = np.arange(len(seg)) / rate - BEFORE
    peak = float(level[times >= SEARCH].max())

    def rel(v):
        return 20 * float(np.log10(v / peak + 1e-12))
    out = {"peak_db": 20 * float(np.log10(peak + 1e-12)), "pre": rel(level[(times >= PRE[0]) & (times < PRE[1])].max())}
    for thr in THRESHOLDS:
        hit = np.flatnonzero((times >= SEARCH) & (env >= peak * 10 ** (thr / 20)))
        out[f"{thr:g}"] = float(times[hit[0]] * 1000) if len(hit) else None
    for ms in AT_MS:
        i = None if out["-20"] is None else int(round((BEFORE + out["-20"] / 1000 + ms / 1000) * rate))
        out[f"at{ms}"] = rel(level[i]) if i is not None and i < len(level) else None
    return out


def head(x, rate, t, onset_ms, ms):
    a = int(round((t + onset_ms / 1000 - HEAD_BEFORE) * rate))
    return x[a:a + int(round((HEAD_BEFORE + ms / 1000) * rate))]


def diff_db(a, b):
    return 10 * float(np.log10(np.sum((a - b) ** 2) / (np.sum(b ** 2) + 1e-20) + 1e-12))


def head_diffs(rom, copy):
    """(内蔵音色どうしの最も近い差の中央値, 写しの音ごとの最も近い内蔵音色の音との差の中央値・10%・90%) dB"""
    own = [min(diff_db(r, q) for i, q in enumerate(rom) if i != j) for j, r in enumerate(rom)]
    mine = [min(diff_db(c, r) for r in rom) for c in copy]
    return float(np.median(own)), np.percentile(mine, [50, 10, 90])


def hf_envelope(x_hf, rate, t, onset_ms, ms=HF_MS):
    w = int(round(ENV_FRAME_MS / 1000 * rate))
    seg = head(x_hf, rate, t, onset_ms, ms)
    n = len(seg) // w
    return 10 * np.log10(np.mean(seg[:n * w].reshape(n, w) ** 2, axis=1) + 1e-20)


def env_diffs(rom, copy):
    """(内蔵音色どうしの最も近い包絡の差の中央値, 写しの音ごとの最も近い内蔵音色の音との差の中央値・10%・90%) dB。床は内蔵音色の山から HF_FLOOR 下"""
    floor = max(float(r.max()) for r in rom) - HF_FLOOR
    rom = [np.maximum(r, floor) for r in rom]
    copy = [np.maximum(c, floor) for c in copy]

    def d(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))
    own = [min(d(r, q) for i, q in enumerate(rom) if i != j) for j, r in enumerate(rom)]
    mine = [min(d(c, r) for r in rom) for c in copy]
    return float(np.median(own)), np.percentile(mine, [50, 10, 90])


def spread(rows, key):
    v = [r[key] for r in rows if r[key] is not None]
    if not v:
        return "   (none)          "
    p10, p50, p90 = np.percentile(v, [10, 50, 90])
    return f"{p50:6.2f} [{p10:6.2f} {p90:6.2f}]"


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="内蔵音色とその写しの頭の立ち上がりを並べる")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--values", required=True)
    r.add_argument("--patch", type=int, required=True)
    r.add_argument("--set", action="append", default=[], metavar="FIELD=V")
    r.add_argument("--port", required=True)
    r.add_argument("--device", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--blocks", default="2,4")
    r.add_argument("--sweep", action="append", default=[], metavar="FIELD=RANGE")
    r.add_argument("--repeat", type=int, default=20)
    r.add_argument("--rom-repeat", type=int, default=20)
    r.add_argument("--hold", type=float, default=0.15)
    r.add_argument("--reuse-only", action="store_true", help="録ってある録音を読み直すだけ。使い回せなければ録らずに止まる")
    r.add_argument("--hf-hz", type=float, help="高い帯域の包絡で頭を比べる（この周波数より上）")
    r.add_argument("--hf-ms", type=float, default=HF_MS, help="高い帯域の包絡を見る長さ（ms）")
    r.add_argument("--onset-db", type=float, default=THRESHOLDS[0], choices=THRESHOLDS, help="頭を揃える立ち上がりの高さ（山からの dB）")
    r.add_argument("--json")
    args = ap.parse_args(argv)
    mf.REUSE_ONLY = args.reuse_only
    onset = f"{args.onset_db:g}"
    values = json.loads(Path(args.values).read_text(encoding="utf-8"))
    k = args.patch
    sets = {n: int(v) for n, v in (p.split("=") for s_ in args.set for p in s_.split(","))}
    voice = dict(vf.base_voice(values, k), **sets)
    sweeps = [(n, vf.parse_range(r_)) for n, r_ in (v.split("=") for v in args.sweep)]
    combos = list(itertools.product(*[r_ for _, r_ in sweeps]))
    voices = [dict(voice, **dict(zip([n for n, _ in sweeps], c))) for c in combos]
    blocks = [int(b) for b in args.blocks.split(",")]
    vf.set_hold(args.hold)
    sg, plan = vf.song(k, voices, blocks, args.repeat, args.rom_repeat)
    wav = Path(args.out)
    mf.record_if_needed(sg, wav, args.port, args.device)
    rate, x = hwcheck.read_wav(str(wav))
    x = np.asarray(x, dtype=float)
    x = vf.highpass(x - np.median(x), rate)
    shift = vf.find_shift(x, rate, plan)
    rows = [dict(onsets(x, rate, t + shift), block=b, rom=j < 0, voice=j, t=t + shift) for j, b, t in plan]
    print(f"patch {k}; {args.port}; shift {shift:.4f} s; {len(rows)} notes")
    print("median [10% 90%]. ms from the planned key-on until the level first reaches the peak minus N dB; "
          "dB from the peak before the key-on, and at the times after the -20 dB onset")
    heads = []
    if args.hf_hz:
        X = np.fft.rfft(x)
        X[np.fft.rfftfreq(len(x), 1 / rate) < args.hf_hz] = 0
        x_hf = np.fft.irfft(X, len(x))
        del X
    for b in blocks:
        for rom in (True, False):
            rs = [o for o in rows if o["block"] == b and o["rom"] == rom]
            print(f"  b{b} {'rom ' if rom else 'copy'} n={len(rs):3d} peak {np.median([o['peak_db'] for o in rs]):6.1f} dBFS | pre {spread(rs, 'pre')} | "
                  + " | ".join(f"{t:g}dB {spread(rs, f'{t:g}')}" for t in THRESHOLDS))
            print("             " + " | ".join(f"{ms}ms {spread(rs, f'at{ms}')}" for ms in AT_MS))
        if args.hf_hz:
            rom_env = [hf_envelope(x_hf, rate, o["t"], o[onset], args.hf_ms) for o in rows if o["block"] == b and o["rom"] and o[onset] is not None]
            for v, c in enumerate(combos):
                mine = [hf_envelope(x_hf, rate, o["t"], o[onset], args.hf_ms) for o in rows if o["block"] == b and o["voice"] == v and o[onset] is not None]
                limit, (m50, m10, m90) = env_diffs(rom_env, mine)
                name = dict(zip([n for n, _ in sweeps], c))
                heads.append({"block": b, "hf": args.hf_hz, "ms": args.hf_ms, "voice": name, "limit": limit, "median": float(m50), "over": float(m50 - limit)})
                print(f"  b{b} >{args.hf_hz:g}Hz envelope {args.hf_ms:g}ms: rom vs rom {limit:5.1f} dB; {name or 'copy'} vs nearest rom {m50:5.1f} "
                      f"[{m10:5.1f} {m90:5.1f}] dB; over the limit {m50 - limit:+.1f} dB")
            continue
        for ms in HEADS_MS:
            rom_heads = [head(x, rate, o["t"], o[onset], ms) for o in rows if o["block"] == b and o["rom"] and o[onset] is not None]
            for v, c in enumerate(combos):
                mine = [head(x, rate, o["t"], o[onset], ms) for o in rows if o["block"] == b and o["voice"] == v and o[onset] is not None]
                limit, (m50, m10, m90) = head_diffs(rom_heads, mine)
                name = dict(zip([n for n, _ in sweeps], c))
                heads.append({"block": b, "ms": ms, "voice": name, "limit": limit, "median": float(m50), "over": float(m50 - limit)})
                print(f"  b{b} head {ms}ms: rom vs rom {limit:6.1f} dB; {name or 'copy'} vs nearest rom {m50:6.1f} [{m10:6.1f} {m90:6.1f}] dB; "
                      f"over the limit {m50 - limit:+.1f} dB")
    if args.json:
        Path(args.json).write_text(json.dumps({"patch": k, "voice": voice, "heads": heads, "notes": rows}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
