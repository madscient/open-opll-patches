"""リズムの CYM・HH・SD の線（位相をビットで作る音の、周波数の並び）を、OPL2 の模型で MULT を振って描いた線と突き合わせ、HH と CYM の
MULT の倍率を選ぶ。

    py analysis/rhythmlines.py scan --rec out/hw/rhythm_take1.wav --engine NukedEngineApi.dll [--inst CYM] [--json OUT.json]

OPLL の録音は rhythmrec.py の曲（ch6〜8 を F-Num 290、ブロック 2・4・6）。OPL2（YM3812）は、リズムの位相の式と雑音の作り方が
OPLL と同じ（模型の読み）なので、OPL2 のリズムモードで同じ周波数（F-Num は OPLL の 2 倍）にして描けば、線の位置は MULT だけで決まる。
HH の MULT（ch7 のモジュレータ）と CYM の MULT（ch8 のキャリア）を、倍率の違う値（OPL2 のレジスタ 0〜10、12、14）の組で振って描く。
線は、録音と描画のそれぞれで頭から SPAN の振幅スペクトルの山（最大から TOP_DB 以内、LINES 本まで）。録音の線のうち、描画の線が
MATCH_HZ 以内にある割合を合い方とし、全部のブロックの和が最大の組を選ぶ。描画の線が多すぎて何にでも合う組を避けるため、描画の線のうち
録音の線が近くにある割合も掛ける。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "harness"))
import hwcheck  # noqa: E402
import rhythmrec  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

R = vgm.VGM_RATE
SPAN = (0.003, 0.15)
TOP_DB = 25.0
LINES = 20
MATCH_HZ = 8.0
RATE = 48000
# OPL2 のスロットの番号（レジスタの下位）: ch7 のモジュレータ（HH）0x11、キャリア（SD）0x14。ch8 のモジュレータ（TOM）0x12、キャリア（CYM）0x15
SLOT = {"HH": 0x11, "SD": 0x14, "TOM": 0x12, "CYM": 0x15}
BIT = {"HH": 0x01, "CYM": 0x02, "TOM": 0x04, "SD": 0x08}
# 倍率の違う MULT のレジスタ値（11・13・15 は 10・12・14 と同じ倍率。模型の表で）
MULTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14]


def opl2_song(inst, block, mult_hh, mult_cym, hold=0.3):
    """OPL2 のリズムモードで inst を 1 音鳴らす。エンベロープは AR = 15・DR = 0・SL = 0・EGT = 1 で、満量のまま続ける"""
    fnum = 2 * rhythmrec.FNUM
    ev = [(0, 0x01, 0x20), (0, 0xBD, 0x20)]
    for ch in (6, 7, 8):
        ev += [(0, 0xA0 + ch, fnum & 0xFF), (0, 0xB0 + ch, (block << 2) | (fnum >> 8))]
    for name, slot in SLOT.items():
        mult = mult_hh if name == "HH" else mult_cym if name == "CYM" else 1
        ev += [(0, 0x20 + slot, 0x20 | mult), (0, 0x40 + slot, 0x00), (0, 0x60 + slot, 0xF0), (0, 0x80 + slot, 0x00), (0, 0xE0 + slot, 0x00)]
    on = round(0.05 * R)
    ev += [(on, 0xBD, 0x20 | BIT[inst]), (on + round(hold * R), 0xBD, 0x20)]
    w = vgm.Writer("YM3812", 3579545)
    for t, reg, val in ev:
        w.wait(t - w.time)
        w.write(reg, val)
    w.wait(on + round((hold + 0.05) * R) - w.time)
    return vgm.read(w.to_bytes(), "YM3812"), 0.05


def lines(x, rate, t0):
    seg = x[int((t0 + SPAN[0]) * rate):int((t0 + SPAN[1]) * rate)]
    seg = (seg - seg.mean()) * np.hanning(len(seg))
    m = 1 << int(np.ceil(np.log2(len(seg) * 4)))
    spec = np.abs(np.fft.rfft(seg, m))
    f = np.arange(len(spec)) * rate / m
    s = 20 * np.log10(spec + 1e-12)
    loc = [k for k in range(2, len(s) - 2) if s[k] > s[k - 1] and s[k] >= s[k + 1] and 100 < f[k] < 21000]
    if not loc:
        return []
    top = max(s[k] for k in loc)
    loc = sorted((k for k in loc if s[k] > top - TOP_DB), key=lambda k: -s[k])[:LINES]
    return sorted(float(f[k]) for k in loc)


def spectrum(x, rate, t0):
    """頭から SPAN の振幅スペクトル（dB、最大を 0、CORR_FLOOR で切る）を、CORR_GRID の周波数の格子で返す"""
    seg = x[int((t0 + SPAN[0]) * rate):int((t0 + SPAN[1]) * rate)]
    seg = (seg - seg.mean()) * np.hanning(len(seg))
    m = 1 << int(np.ceil(np.log2(len(seg) * 4)))
    spec = 20 * np.log10(np.abs(np.fft.rfft(seg, m)) + 1e-12)
    f = np.arange(len(spec)) * rate / m
    # 格子の幅の中の最大を取る（線の位置が数 Hz ずれても同じ升に入る）
    edges = np.append(CORR_GRID, CORR_GRID[-1] + CORR_STEP)
    idx = np.searchsorted(edges, f) - 1
    out = np.full(len(CORR_GRID), -200.0)
    ok = (idx >= 0) & (idx < len(CORR_GRID))
    np.maximum.at(out, idx[ok], spec[ok])
    return np.maximum(out - out.max(), CORR_FLOOR)


CORR_STEP = 20.0
CORR_GRID = np.arange(200.0, 20000.0, CORR_STEP)
CORR_FLOOR = -40.0


def correlation(a, b):
    # 両方を升 1 つ分ずつ広げてから比べる。OPL2 の模型の線のうち折り返しの絡むものが、OPLL の録音より 12Hz 低く出て（ブロック 4 の
    # 425・1311・2184Hz と 437・1323・2196Hz）、升をまたいだ
    a = np.maximum(np.maximum(a, np.roll(a, 1)), np.roll(a, -1))
    b = np.maximum(np.maximum(b, np.roll(b, 1)), np.roll(b, -1))
    a, b = a - a.mean(), b - b.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1e-12))


def agreement(rec, ren):
    if not rec or not ren:
        return 0.0
    a = np.mean([np.min(np.abs(np.array(ren) - f)) < MATCH_HZ for f in rec])
    b = np.mean([np.min(np.abs(np.array(rec) - f)) < MATCH_HZ for f in ren])
    return float(a * b)


def record_lines(path, inst):
    rate, x = hwcheck.read_wav(path)
    x = x - np.median(x)
    found = np.array(hwcheck.find_onsets(x, rate)) / rate
    plan = rhythmrec.notes()
    offset = found[0] - plan[0][2]
    out = {}
    for name, block, on, off in plan:
        if name != inst:
            continue
        t0 = on + offset
        near = found[np.abs(found - t0) < 0.03]
        t0 = near[0] if len(near) else t0
        out[block] = (lines(x, rate, t0), spectrum(x, rate, t0))
    return out


def scan(args):
    rec = record_lines(args.rec, args.inst)
    print(f"recording lines ({args.inst}):")
    for b, (ls, _) in rec.items():
        print(f"  block {b}: " + " ".join(f"{f:.0f}" for f in ls))
    scores = {"lines": {}, "corr": {}}
    for mh in MULTS:
        for mc in MULTS:
            total_l = total_c = 0.0
            for block, (rl, rs) in rec.items():
                song, t0 = opl2_song(args.inst, block, mh, mc)
                rate, left, _ = vgm2wav.render(song, args.engine, "OPL2", rate=RATE)
                x = np.array(left, dtype=float)
                total_l += agreement(rl, lines(x, rate, t0))
                total_c += correlation(rs, spectrum(x, rate, t0))
            scores["lines"][(mh, mc)] = total_l / len(rec)
            scores["corr"][(mh, mc)] = total_c / len(rec)
    for name, sc in scores.items():
        order = sorted(sc, key=lambda k: -sc[k])
        print(f"best (HH MULT, CYM MULT) by {name}:")
        for k in order[:6]:
            print(f"  {k}: {sc[k]:.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps({"inst": args.inst, "recording_lines": {b: v[0] for b, v in rec.items()},
                                               "scores": {n: {f"{k[0]},{k[1]}": v for k, v in sc.items()} for n, sc in scores.items()}},
                                              indent=1), encoding="utf-8")
    return 0


# ch7 と ch8 の周波数を離して鳴らす曲。同じ周波数では、HH 由来の線と CYM 由来の線が同じ位置に重なり（どちらもビット 3 が基本の 64 倍）、
# MULT の奇数の組が似た線の並びになって分けられなかった。ch7 は F-Num 290 のまま、ch8 の F-Num だけを振る
SPLIT_BLOCK = 4
SPLIT_FNUM8 = [290, 311, 337, 359, 383]
SPLIT_HOLD, SPLIT_GAP = 0.5, 0.3


def split_plan():
    t = rhythmrec.LEAD
    out = []
    for f8 in SPLIT_FNUM8:
        for _ in range(2):
            out.append({"fnum8": f8, "on": t})
            t += SPLIT_HOLD + SPLIT_GAP
    return out


def make_split():
    """OPLL のリズムモードで CYM を鳴らす。ch7 は F-Num 290、ch8 は SPLIT_FNUM8。TEST の b1 で LFO を止める"""
    key = SPLIT_BLOCK << 1
    ev = [(0, 0x0F, 0x02), (0, 0x0E, 0x20), (0, 0x36, 15), (0, 0x37, 0xFF), (0, 0x38, 0xF0 | rhythmrec.VOLUME),
          (0, 0x16, rhythmrec.FNUM & 0xFF), (0, 0x26, key | (rhythmrec.FNUM >> 8)),
          (0, 0x17, rhythmrec.FNUM & 0xFF), (0, 0x27, key | (rhythmrec.FNUM >> 8))]
    end = 0
    for n in split_plan():
        pre = round((n["on"] - 0.1) * R)
        ev += [(pre, 0x18, n["fnum8"] & 0xFF), (pre, 0x28, key | (n["fnum8"] >> 8)),
               (round(n["on"] * R), 0x0E, 0x22), (round((n["on"] + SPLIT_HOLD) * R), 0x0E, 0x20)]
        end = n["on"] + SPLIT_HOLD + SPLIT_GAP
    ev.append((round(end * R), 0x0F, 0x00))
    ev.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", hwcheck.CLOCK)
    for t, reg, val in ev:
        w.wait(t - w.time)
        w.write(reg, val)
    w.wait(round(end * R) - w.time)
    return w


def opl2_split_song(fnum8, mult_hh, mult_cym, hold=0.3):
    song, t0 = opl2_song("CYM", SPLIT_BLOCK, mult_hh, mult_cym, hold)
    ev = [e for e in song.events if e[1] not in (0xA8, 0xB8)]
    f2 = 2 * fnum8
    ev = [(0, 0xA8, f2 & 0xFF), (0, 0xB8, (SPLIT_BLOCK << 2) | (f2 >> 8))] + ev
    return vgm.Vgm(song.chip, song.clock, sorted(ev, key=lambda e: e[0]), song.total_samples), t0


def scan_split(args):
    rate, x = hwcheck.read_wav(args.rec)
    x = x - np.median(x)
    found = np.array(hwcheck.find_onsets(x, rate)) / rate
    plan = split_plan()
    offset = found[0] - plan[0]["on"]
    rec = []
    for n in plan:
        t0 = n["on"] + offset
        near = found[np.abs(found - t0) < 0.03]
        t0 = float(near[0]) if len(near) else t0
        rec.append((n["fnum8"], spectrum(x, rate, t0)))
    scores = {}
    for mh in MULTS:
        for mc in MULTS:
            total = 0.0
            for f8, rs in rec:
                song, t0 = opl2_split_song(f8, mh, mc)
                r, left, _ = vgm2wav.render(song, args.engine, "OPL2", rate=RATE)
                total += correlation(rs, spectrum(np.array(left, dtype=float), r, t0))
            scores[(mh, mc)] = total / len(rec)
    order = sorted(scores, key=lambda k: -scores[k])
    print("best (HH MULT, CYM MULT) by spectrum correlation, ch8 F-Num " + ",".join(str(f) for f in SPLIT_FNUM8) + ":")
    for k in order[:8]:
        print(f"  {k}: {scores[k]:.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps({f"{k[0]},{k[1]}": v for k, v in scores.items()}, indent=1), encoding="utf-8")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="リズムの線を OPL2 の模型の描画と突き合わせ、HH と CYM の MULT を選ぶ")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("scan")
    sc.add_argument("--rec", required=True)
    sc.add_argument("--engine", required=True)
    sc.add_argument("--inst", default="CYM", choices=["CYM", "HH", "SD"])
    sc.add_argument("--json")
    mk = sub.add_parser("make-split", help="ch8 の F-Num を振って CYM を鳴らす VGM を作る")
    mk.add_argument("out")
    ss = sub.add_parser("scan-split", help="make-split の録音を OPL2 の模型の描画と突き合わせる")
    ss.add_argument("--rec", required=True)
    ss.add_argument("--engine", required=True)
    ss.add_argument("--json")
    args = ap.parse_args(argv)
    if args.cmd == "make-split":
        make_split().save(args.out)
        return 0
    if args.cmd == "scan-split":
        return scan_split(args)
    return scan(args)


if __name__ == "__main__":
    sys.exit(main())
