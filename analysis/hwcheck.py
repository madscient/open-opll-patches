"""実チップで鳴らす経路を確かめる VGM を作り、その録音を調べる。

    py analysis/hwcheck.py make OUT.vgm
    py analysis/hwcheck.py analyze REC.wav

make の VGM は、ユーザー音色をほぼ正弦波にして ch0 で F-Num 290・ブロック 4（約 440Hz）を鳴らす。
  A: LEAD_A から 0.5 秒おきに 8 回、0.25 秒ずつキーオンする（書き込みの時刻のずれを、立ち上がりの間隔から測る）
  B: T_B から 4 秒の 1 音。途中の EVENTS の時刻に書き込む（書き込みで音が乱れないか、位相と音量が続くかを見る）
analyze は録音の 1 チャンネル目を使う。録音の頭の位置は問わない（立ち上がりから並びを見つける）。
"""
import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))
import vgm  # noqa: E402

CLOCK = 3579545
R = vgm.VGM_RATE
PATCH = [0x21, 0x21, 0x3F, 0x00, 0xF0, 0xF0, 0x00, 0x0F]
FNUM, BLOCK = 290, 4
EXPECTED_HZ = FNUM * (CLOCK / 72) / 2 ** (19 - BLOCK)
LEAD_A, STEP_A, HOLD_A, COUNT_A = 0.5, 0.5, 0.25, 8
T_B, HOLD_B = 5.0, 4.0
DC_LEN = 0.1
GUARD_MS, FIT_MS = 40, 50
# (T_B からの秒, 名前, 書き込み)。"dc" は DC_LEN の後に元に戻す
EVENTS = [
    (1.0, "rewrite 00h-07h (same values)", [(i, v) for i, v in enumerate(PATCH)]),
    (2.0, "rewrite 30h (same value)", [(0x30, 0x00)]),
    (3.0, "C.DC on for 0.1 s", [(0x03, PATCH[3] | 0x10)]),
]


def make_song():
    events = [(0, i, v) for i, v in enumerate(PATCH)] + [(0, 0x30, 0x00), (0, 0x10, FNUM & 0xFF)]
    key = (BLOCK << 1) | (FNUM >> 8)
    for i in range(COUNT_A):
        on = LEAD_A + STEP_A * i
        events += [(round(on * R), 0x20, 0x10 | key), (round((on + HOLD_A) * R), 0x20, key)]
    events.append((round(T_B * R), 0x20, 0x10 | key))
    for offset, name, writes in EVENTS:
        events += [(round((T_B + offset) * R), reg, val) for reg, val in writes]
        if name.startswith("C.DC"):
            events.append((round((T_B + offset + DC_LEN) * R), 0x03, PATCH[3]))
    events.append((round((T_B + HOLD_B) * R), 0x20, key))
    events.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", CLOCK)
    for t, reg, val in events:
        w.wait(t - w.time)
        w.write(reg, val)
    w.wait(round((T_B + HOLD_B + 0.5) * R) - w.time)
    return w


def read_wav(path):
    """PCM（16・24・32 ビット）と 32 ビット浮動小数点の WAV を読み、(標本化周波数, 1 チャンネル目) を返す"""
    data = Path(path).read_bytes()
    if data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    pos, fmt, payload = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", body)
            if fmt[0] == 0xFFFE and len(body) >= 26:
                fmt = (struct.unpack_from("<H", body, 24)[0],) + fmt[1:]
        elif cid == b"data":
            payload = body
        pos += 8 + size + (size & 1)
    if fmt is None or payload is None:
        raise ValueError("missing fmt or data chunk")
    tag, channels, rate, _, align, bits = fmt
    frames = len(payload) // align
    if tag == 3 and bits == 32:
        x = np.frombuffer(payload[:frames * align], dtype="<f4").astype(np.float64)
    elif tag == 1 and bits in (16, 32):
        x = np.frombuffer(payload[:frames * align], dtype=f"<i{bits // 8}").astype(np.float64) / 2 ** (bits - 1)
    elif tag == 1 and bits == 24:
        b = np.frombuffer(payload[:frames * align], dtype=np.uint8).reshape(-1, 3)
        v = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float64) / 2 ** 23
    else:
        raise ValueError(f"unsupported WAV format: tag {tag}, {bits} bits")
    return rate, x.reshape(-1, channels)[:, 0]


def envelope(x, rate):
    n = max(1, rate // 1000)
    k = len(x) // n
    return np.abs(x[:k * n]).reshape(k, n).max(axis=1), n


def find_onsets(x, rate):
    env, n = envelope(x - np.median(x), rate)
    high = 0.3 * np.percentile(env, 99)
    low = 0.1 * np.percentile(env, 99)
    onsets, armed, quiet = [], False, 0
    for i, v in enumerate(env):
        if v < low:
            quiet += 1
            if quiet >= 50:
                armed = True
        else:
            quiet = 0
        if armed and v >= high:
            j = i * n
            seg = np.abs(x[max(0, j - n):j + n] - np.median(x))
            onsets.append(max(0, j - n) + int(np.argmax(seg >= high)))
            armed = False
    return onsets


def peak_frequency(x, rate):
    windowed = (x - x.mean()) * np.hanning(len(x))
    m = len(x) * 8
    spec = np.abs(np.fft.rfft(windowed, m))
    k = int(np.argmax(spec[1:])) + 1
    a, b, c = np.log(spec[k - 1:k + 2])
    return (k + 0.5 * (a - c) / (a - 2 * b + c)) * rate / m


def fit_sine(x, t, hz):
    """x ≈ p·cos(2πft) + q·sin(2πft) + c。(振幅, 位相 rad, 当てはめの関数)"""
    w = 2 * math.pi * hz
    basis = np.stack([np.cos(w * t), np.sin(w * t), np.ones_like(t)], axis=1)
    (p, q, c), *_ = np.linalg.lstsq(basis, x, rcond=None)
    return math.hypot(p, q), math.atan2(-q, p), lambda tt: p * np.cos(w * tt) + q * np.sin(w * tt) + c


def measure(path):
    """録音を調べた結果を dict で返す。立ち上がりが足りなければ events は空"""
    rate, x = read_wav(path)
    onsets = find_onsets(x, rate)
    result = {"rate": rate, "seconds": len(x) / rate, "onsets": len(onsets), "events": []}
    if len(onsets) < COUNT_A + 1:
        return result
    a = np.array(onsets[:COUNT_A], dtype=np.float64)
    result["interval_dev_ms"] = (np.diff(a) / rate - STEP_A) * 1000
    # 間隔では 1 回の遅れが前後 2 つの間隔に出るので、立ち上がりごとに予定からのずれも出す。録音の頭の位置は
    # 分からないので、ずれの中央値を 0 とする
    schedule = np.array([LEAD_A + STEP_A * i for i in range(COUNT_A)] + [T_B])
    off = np.array(onsets[:COUNT_A + 1], dtype=np.float64) / rate - schedule
    result["onset_dev_ms"] = (off - np.median(off)) * 1000
    b0 = onsets[COUNT_A]
    hz = peak_frequency(x[b0 + int(0.2 * rate):b0 + int(0.9 * rate)], rate)
    result["hz"] = hz

    # 当てはめの枠は、書き込みの予定の時刻から GUARD_MS 離す。実チップでは書き込みが 30ms 余り遅れて届くことがあり、
    # 枠に書き込みの前後が混じると位相と音量を取り違える
    ms = rate // 1000
    t = np.arange(len(x)) / rate
    for offset, name, _ in EVENTS:
        te = b0 + int(offset * rate)
        tb = te + int(DC_LEN * rate) if name.startswith("C.DC") else te
        pre = slice(te - (GUARD_MS + FIT_MS) * ms, te - GUARD_MS * ms)
        post = slice(tb + GUARD_MS * ms, tb + (GUARD_MS + FIT_MS) * ms)
        amp0, ph0, f0 = fit_sine(x[pre], t[pre], hz)
        amp1, ph1, _ = fit_sine(x[post], t[post], hz)
        ev = {"name": name,
              "phase_jump_deg": math.degrees((ph1 - ph0 + math.pi) % (2 * math.pi) - math.pi),
              "level_db": 20 * math.log10(amp1 / amp0), "glitch_ratio": None}
        if tb == te:
            # 書き込みの前の枠の当てはめを延ばし、書き込みの近くの残差がふだんの何倍かを見る
            base = np.abs(x[pre] - f0(t[pre])).max()
            around = slice(te - GUARD_MS * ms, te + GUARD_MS * ms)
            ev["glitch_ratio"] = np.abs(x[around] - f0(t[around])).max() / base
        result["events"].append(ev)
    return result


def analyze(path):
    r = measure(path)
    print(f"{path}: {r['rate']} Hz, {r['seconds']:.2f} s, onsets found: {r['onsets']} (expected {COUNT_A + 1})")
    if not r["events"]:
        print("  not enough onsets; check the recording level and that the whole VGM was recorded")
        return 1
    dev = r["onset_dev_ms"]
    print("A+B: key-on minus schedule, median removed [ms]: " + " ".join(f"{v:+.2f}" for v in dev))
    print(f"     within 1 ms: {int((np.abs(dev) <= 1).sum())} / {len(dev)}, max |dev| {np.abs(dev).max():.2f} ms")
    print(f"B: pitch {r['hz']:.3f} Hz, ratio to {EXPECTED_HZ:.3f} Hz: {r['hz'] / EXPECTED_HZ:.5f}")
    for ev in r["events"]:
        line = f"  {ev['name']}: phase jump {ev['phase_jump_deg']:+.2f} deg, level {ev['level_db']:+.3f} dB"
        if ev["glitch_ratio"] is not None:
            line += f", residual near the write / before it: {ev['glitch_ratio']:.2f}"
        print(line)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="実チップで鳴らす経路を確かめる VGM を作り、その録音を調べる")
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("out")
    an = sub.add_parser("analyze")
    an.add_argument("wav")
    args = ap.parse_args(argv)
    if args.cmd == "make":
        make_song().save(args.out)
        return 0
    return analyze(args.wav)


if __name__ == "__main__":
    sys.exit(main())
