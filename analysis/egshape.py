"""EG の刻み・底での切れ・SL 15 の深さ・アタックの段を、実チップで測る。

    py analysis/egshape.py make OUT.vgm
    py analysis/egshape.py analyze REC.wav
    py analysis/egshape.py model --engine ENGINE.dll    # 同じ曲を模型で描いて同じ解析をかける（解析の確かめ）

ch0 のユーザー音色を鳴らす。音量 0、ブロック 4・F-Num 290（基本 440Hz）、KSR 0、AM・VIB なし。大きさは線ごとの同期検波（基本の周期の
整数倍の窓で、録音に掛けた複素正弦波を平均）で取る。
- a_dr2: キャリアだけ（MULT 1）。AR 15・DR 2・SL 15・EGT 1 で減衰させ、−0.5〜−30dB の段の高さと間隔を 2 周期の窓で測る
- b_side: キャリア（MULT 2、880Hz）を AR 15・DR 0・SL 0・EGT 1 で鳴らし続け、モジュレータ（MULT 1、TL 0）を EGT 0・RR 4 で押したまま
  減衰させる。上の第 1 側帯（1320Hz）の大きさを、キャリアに対する dB で 10 周期の窓で追い、途中で切れるかを見る。出口の大きさは深い所が
  DAC の刻みで決まり、EG が切れるのか出力が 0 に丸まるのかを見分けられない。側帯はキャリアが大きいまま出るので、その外で見える
- c_sl15・c_sl14: キャリアだけ。AR 15・DR 4・EGT 1 で押したまま、SL 15・14 の持続の高さを 20 周期の窓で測る
- c_side15・c_side14: b_side と同じ線の組で、モジュレータを EGT 1・DR 4・SL 15・14 にして、側帯の止まる高さを測る
- d_ar4・d_ar3: キャリアだけ（MULT 8、3520Hz。1 周期の窓が 0.28ms になる）。無音から AR 4・3（DR 0・SL 0）でキーオンし、立ち上がりの
  段を 1 周期の窓で数える
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harness"))
import fixedrate as fx  # noqa: E402
import hwcheck  # noqa: E402
import opllpatch as op  # noqa: E402
import vgm  # noqa: E402

R = vgm.VGM_RATE
BLOCK, FNUM = 4, 290
LEAD = 0.5
BASE = {name: 0 for name in op.FIELDS}
BASE.update({"M.TL": 63, "M.AR": 0, "C.ML": 1, "C.EG": 1, "C.AR": 15, "C.RR": 15})
KILL = dict(BASE)
SIDE = {"C.ML": 2, "C.DR": 0, "C.SL": 0, "M.ML": 1, "M.TL": 0, "M.AR": 15, "M.DR": 0, "M.SL": 0}
# (名前, 音色の値, 押す秒, 離した後の秒)
CASES = [
    ("a_dr2", {"C.DR": 2, "C.SL": 15}, 7.0, 0.5),
    ("b_side", dict(SIDE, **{"M.EG": 0, "M.RR": 4}), 3.0, 0.5),
    ("c_sl15", {"C.DR": 4, "C.SL": 15}, 4.0, 0.5),
    ("c_sl14", {"C.DR": 4, "C.SL": 14}, 4.0, 0.5),
    ("c_side15", dict(SIDE, **{"M.EG": 1, "M.DR": 4, "M.SL": 15}), 4.0, 0.5),
    ("c_side14", dict(SIDE, **{"M.EG": 1, "M.DR": 4, "M.SL": 14}), 4.0, 0.5),
    ("d_ar4", {"C.AR": 4, "C.DR": 0, "C.SL": 0, "C.ML": 8}, 3.0, 0.5),
    ("d_ar3", {"C.AR": 3, "C.DR": 0, "C.SL": 0, "C.ML": 8}, 5.0, 0.5),
]
STEP_TOP, STEP_BOTTOM = 0.5, 30.0     # a の段は、鳴らし始めから -0.5〜-30dB で見る
PLAT_TOL, PLAT_MIN = 0.06, 4
ATT_TOL, ATT_MIN = 0.5, 6             # d の段: 6 窓（1.7ms）以上が 0.5dB の内に収まる所を平らな区間とする
CUT_DB = 10.0                         # b の切れ: 2 窓（45ms）の間にこれより大きく下がったら切れとする


def key():
    return (BLOCK << 1) | (FNUM >> 8)


def make_song():
    ev = [(0, 0x10, FNUM & 0xFF), (0, 0x30, 0x00), (0, 0x20, key())]
    t = LEAD
    for _, vals, hold, rel in CASES:
        pre = round((t - 0.1) * R)
        ev += [(pre, i, v) for i, v in enumerate(op.encode(dict(BASE, **vals)))]
        ev += [(round(t * R), 0x20, 0x10 | key()), (round((t + hold) * R), 0x20, key())]
        kill = round((t + hold + rel - 0.15) * R)
        ev += [(kill, i, v) for i, v in enumerate(op.encode(KILL))]
        t += hold + rel
    ev.sort(key=lambda e: e[0])
    w = vgm.Writer("YM2413", hwcheck.CLOCK)
    for tt, reg, val in ev:
        w.wait(tt - w.time)
        w.write(reg, val)
    w.wait(round((t + 0.3) * R) - w.time)
    return w


def lockin(x, rate, f, t0, t1, n_sec, hop_sec):
    """t0〜t1 の、n_sec 秒の窓（hop_sec 秒ずつ進む）ごとの (窓の中心の秒, 周波数 f の振幅)"""
    n = max(1, int(round(n_sec * rate)))
    hop = max(1, int(round(hop_sec * rate)))
    a, b = int(t0 * rate), int(t1 * rate)
    t = np.arange(a, b) / rate
    z = x[a:b] * np.exp(-2j * np.pi * f * t)
    c = np.concatenate([[0], np.cumsum(z)])
    starts = np.arange(0, len(z) - n, hop)
    amp = 2 * np.abs((c[starts + n] - c[starts]) / n)
    return (a + starts + n / 2) / rate, amp


def frequency(x, rate, t0, t1, f0=440.0):
    """t0〜t1 の同期検波の位相の傾きから周波数を詰める"""
    for _ in range(2):
        a, b = int(t0 * rate), int(t1 * rate)
        t = np.arange(a, b) / rate
        z = x[a:b] * np.exp(-2j * np.pi * f0 * t)
        n = int(round(4 * rate / f0))
        ph = np.unwrap(np.angle([z[i:i + n].mean() for i in range(0, len(z) - n, n)]))
        f0 += np.polyfit(np.arange(len(ph)) * n / rate, ph, 1)[0] / (2 * np.pi)
    return f0


def onsets(x, rate):
    """音の区間の頭。大きさは 1ms ごとの局所の実効値。ファイル全体の FFT で作るヒルベルト変換の包絡は、急に無音に切れる音の後ろへ裾が
    漏れ（無音の所で −30dB）、2 つの音を 1 つの区間につないだ（7 ビットの EG に直した ymfm の描画）"""
    w = max(1, int(0.001 * rate))
    k = len(x) // w
    level = 20 * np.log10(np.sqrt(np.mean(x[:k * w].reshape(k, w) ** 2, axis=1)) + 1e-9)
    env = np.repeat(level, w)
    floor_db = float(np.percentile(env, 5))
    segs = fx.segments(fx.smooth(env, int(0.005 * rate)), rate, floor_db, 0.2, 0.05)
    return [a / rate for a, _ in segs], floor_db


def staircase(t, db):
    """平らな区間（PLAT_MIN 窓以上が、始まりの窓から PLAT_TOL dB の内に収まる所）を拾い、[(始まりの秒, 大きさの中央値)] を返す。
    窓が段の境目をまたぐと中間の値が出るので、大きさの分布の周期から段を読むと 2 倍に読んだ（模型で 0.76dB と出た）"""
    out = []
    i = 0
    while i < len(db):
        j = i
        while j + 1 < len(db) and abs(db[j + 1] - db[i]) < PLAT_TOL:
            j += 1
        if j - i + 1 >= PLAT_MIN:
            out.append((float(t[i]), float(np.median(db[i:j + 1]))))
            i = j + 1
        else:
            i += 1
    return out


def side_db(x, rate, f, t0, t1, win_cycles, hop_cycles):
    """b_side・c_side の、上の第 1 側帯（3f）の大きさを、押している終わりのキャリア（2f）に対する dB で返す"""
    t, side = lockin(x, rate, 3 * f, t0, t1, win_cycles / f, hop_cycles / f)
    _, car = lockin(x, rate, 2 * f, t0, t1, win_cycles / f, hop_cycles / f)
    ref = float(np.median(car[t > t1 - 0.4]))
    return t, 20 * np.log10(side / ref + 1e-12), 20 * np.log10(car / ref + 1e-12)


def analyze(rate, x, log):
    x = x - np.median(x)
    starts, floor_db = onsets(x, rate)
    if len(starts) != len(CASES):
        log(f"found {len(starts)} notes, expected {len(CASES)}; stop")
        return None
    nominal = [LEAD + sum(h + r for _, _, h, r in CASES[:i]) for i in range(len(CASES))]
    # 区間の頭が予定から外れていれば止める。CPU を全部使う仕事と重ねて録ったとき、書き込みが 354ms 止まり、音の並びが崩れた。
    # 無音から AR 3・4 で立ち上がる音は閾値を越えるのが遅れるので、遅れの側を広く取る
    for (name, *_), s, nm in zip(CASES, starts, nominal):
        late = (s - starts[0]) - (nm - nominal[0])
        if not -0.05 <= late <= (1.0 if name.startswith("d_") else 0.5):
            log(f"{name}: starts {late:+.3f} s from the plan (relative to the first note); stop")
            return None
    f = frequency(x, rate, starts[0] + 0.02, starts[0] + 0.4)
    log(f"frequency {f:.3f} Hz (from a_dr2)")
    # 区間の頭は 5ms の平滑で早めに出るので、a_dr2 の立ち上がり（AR 15）が最大の半分を越えた周期でずれを取る
    t, amp = lockin(x, rate, f, starts[0] - 0.03, starts[0] + 0.05, 1 / f, 1 / f)
    shift = float(t[np.flatnonzero(amp > 0.5 * amp.max())[0]]) - nominal[0]
    out = {}
    for (name, vals, hold, rel), t0, nm in zip(CASES, starts, nominal):
        if name == "a_dr2":
            t, amp = lockin(x, rate, f, t0, t0 + hold, 2 / f, 1 / f)
            top = int(np.argmax(amp[:int(0.05 * f)]))
            t, amp = t[top:], amp[top:]
            db = 20 * np.log10(amp / amp[0] + 1e-12)
            sel = (db < -STEP_TOP) & (db > -STEP_BOTTOM)
            first = np.flatnonzero(db < -STEP_BOTTOM)
            sel[(first[0] if len(first) else len(db)):] = False
            span = t[sel][-1] - t[sel][0]
            plats = staircase(t[sel], db[sel])
            steps = np.diff([p[1] for p in plats])
            gaps = np.diff([p[0] for p in plats])
            vals_, counts = np.unique(np.round(steps, 2), return_counts=True)
            common = sorted(zip(counts, vals_), reverse=True)[:6]
            log(f"{name}: 0.5-30 dB in {span:.3f} s ({29.5 / span:.2f} dB/s); {len(plats)} flat parts; step height median {np.median(steps):.3f} dB "
                f"(most common: {[(float(v), int(c)) for c, v in common]}); time between flat parts median {1000 * np.median(gaps):.1f} ms, "
                f"min {1000 * gaps.min():.1f} ms")
            log("    first flat parts (ms, dB): " + "; ".join(f"({1000 * (p[0] - plats[0][0]):.1f}, {p[1]:.3f})" for p in plats[:12]))
            out[name] = {"step_db_median": float(np.median(steps)), "steps_common": [(float(v), int(c)) for c, v in common],
                         "gap_ms_median": float(1000 * np.median(gaps)), "slope_db_s": 29.5 / span, "flat_parts": len(plats)}
        elif name == "b_side":
            on = nm + shift
            t, sdb, cdb = side_db(x, rate, f, on, on + hold, 10, 10)
            drops = sdb[2:] - sdb[:-2]
            # 変調の深い初めは側帯が上下に揺れる（ymfm の描画で、0.26 秒の 22dB の落ちを切れと取り違えた）。側帯が最大になった後の、
            # 変調が浅くなって単調に下がる所だけで切れを探す
            peak = int(np.argmax(sdb[t < on + 1.2]))
            drops[:peak + 2] = 0.0
            i = int(np.argmin(drops))
            cut = drops[i] < -CUT_DB
            before = float(sdb[i])
            after = float(np.median(sdb[i + 3:])) if i + 3 < len(sdb) else None
            # 切れる前の傾き: 切れの 0.3 秒前から 0.05 秒前まで
            pre = (t > t[i] - 0.3) & (t < t[i] - 0.05)
            slope = float(np.polyfit(t[pre], sdb[pre], 1)[0]) if pre.sum() > 3 else None
            log(f"{name}: largest drop over 2 windows {drops[i]:.1f} dB at {t[i] - on:.3f} s after key-on "
                f"({'cut' if cut else 'no cut'}); sideband before {before:.1f} dB, after {after if after is None else round(after, 1)} dB "
                f"(re carrier at the end); slope before {slope if slope is None else round(slope, 1)} dB/s")
            log("    sideband every 0.1 s from key-on (dB): " + " ".join(f"{sdb[int(np.argmin(np.abs(t - on - s)))]:.1f}"
                                                                         for s in np.arange(0.1, hold - 0.05, 0.1)))
            out[name] = {"cut": bool(cut), "drop_db": float(drops[i]), "cut_s": float(t[i] - on), "before_db": before,
                         "after_db": after, "slope_db_s": slope}
        elif name.startswith("c_side"):
            on = nm + shift
            t, sdb, _ = side_db(x, rate, f, on, on + hold, 20, 5)
            late = float(np.median(sdb[t > on + hold - 1.0]))
            mid = float(np.median(sdb[(t > on + hold - 2.0) & (t < on + hold - 1.0)]))
            log(f"{name}: sideband {late:.2f} dB in the last 1 s, {mid:.2f} dB in the second to last 1 s (re carrier at the end)")
            out[name] = {"sideband_db": late, "before_db": mid}
        elif name.startswith("c_"):
            t, amp = lockin(x, rate, f, t0 + 0.005, t0 + hold, 20 / f, 5 / f)
            ref = float(amp[:2].max())
            db = 20 * np.log10(amp / ref + 1e-12)
            late = float(np.median(db[t > t0 + hold - 1.0]))
            mid = float(np.median(db[(t > t0 + hold - 2.0) & (t < t0 + hold - 1.0)]))
            log(f"{name}: sustain {late:.2f} dB in the last 1 s, {mid:.2f} dB in the second to last 1 s")
            out[name] = {"sustain_db": late, "before_db": mid}
        else:
            # 無音から立ち上がる音は、区間の閾値を越えるのがキーオンより遅れるので、a_dr2 で取ったずれと予定の時刻からキーオンを置く
            # （書き込みの遅れがあれば、その分だけ後ろにずれる）
            on = nm + shift
            fd = f * vals["C.ML"]
            t, amp = lockin(x, rate, fd, on - 0.05, on + hold, 2 / fd, 1 / fd)
            ref = float(np.median(amp[t > on + hold - 0.5]))
            db = 20 * np.log10(amp / ref + 1e-12)
            top = np.flatnonzero(db > -0.2)
            t_top = t[top[0]] if len(top) else None
            seg = (t >= on - 0.02) & (t <= (t_top + 0.005 if t_top is not None else on + hold)) & (db > -45)
            # 深い所（-38dB で DAC の約 3 段）では 1 周期の窓の大きさが ±0.4dB 揺れるので、ATT_TOL dB の内の揺れは平らとみなす
            plats = []
            i, tt, dd = 0, t[seg], db[seg]
            while i < len(dd):
                j = i
                while j + 1 < len(dd) and abs(dd[j + 1] - dd[i]) < ATT_TOL:
                    j += 1
                if j - i + 1 >= ATT_MIN:
                    level = float(np.median(dd[i:j + 1]))
                    if plats and abs(level - plats[-1][1]) < ATT_TOL:
                        plats[-1] = (plats[-1][0], (plats[-1][1] + level) / 2)
                    else:
                        plats.append((float(tt[i] - on), level))
                    i = j + 1
                else:
                    i += 1
            jumps = np.diff([p[1] for p in plats])
            rise = plats[-1][1] - plats[0][1] if len(plats) > 1 else 0.0
            share = float(jumps[jumps > 1.0].sum() / rise) if rise > 0 else None
            log(f"{name}: reaches -0.2 dB {None if t_top is None else round(t_top - on, 3)} s after the planned key-on; {len(plats)} flat parts "
                f"(within {ATT_TOL} dB for {ATT_MIN} windows of 2 cycles of {fd:.0f} Hz); jumps over 1 dB cover {share if share is None else round(share, 3)} of the rise")
            log("    (start s, level dB): " + "; ".join(f"({p[0]:.4f}, {p[1]:.2f})" for p in plats))
            out[name] = {"rise_s": None if t_top is None else float(t_top - on), "flat_parts": [(round(p[0], 4), round(p[1], 2)) for p in plats],
                         "jump_share": share}
    log(f"floor {floor_db:.1f} dB (envelope 5th percentile); start shift {shift:.3f} s")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="EG の刻み・底での切れ・SL 15 の深さ・アタックの段を測る")
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("out")
    an = sub.add_parser("analyze")
    an.add_argument("rec")
    md = sub.add_parser("model")
    md.add_argument("--engine", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "make":
        make_song().save(args.out)
        return 0
    if args.cmd == "analyze":
        rate, x = hwcheck.read_wav(args.rec)
    else:
        import vgm2wav
        song = vgm.read(make_song().to_bytes(), "YM2413")
        rate, left, _ = vgm2wav.render(song, args.engine, "OPLL", rate=hwcheck.CLOCK // 72)
        x = fx.fill_write_gaps(np.array(left, dtype=float))
    return 0 if analyze(rate, x, print) is not None else 1


if __name__ == "__main__":
    sys.exit(main())
