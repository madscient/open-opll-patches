"""drfreezeに早い点（2〜25ms）を足し、横軸を予定の時刻にして、速い減衰の曲線を読む。MGA の経路で使う。

    py estimate/drearly.py truth --seed S --truths 1,...,12 --engine DLL [--json OUT]                                            # 模型
    py estimate/drearly.py truth --seed S --truths K --engine DLL --port MSXGCA:COMn --device N --out REC.wav [--json OUT]       # 実チップ
    py estimate/drearly.py rom --patches K --engine DLL --port MSXGCA:COMn --device N --out REC.wav [--json OUT]

引数と出力は drfreeze と同じ。違いは 3 つ:
- 替える時刻に EARLY を足す。MGA の書き込みは予定から 0.1ms 以内に届くので、横軸は予定の時刻（キーオンから替えるまで）にする。SPFM の台は
  書き込みが数〜数十 ms 遅れることがあり、この形では使えない
- 確かめの音色は速い減衰の組（fast_truth）
- 録音と曲の時刻のずれを、探り音色だけの音の長さで決める（notes_by_ref_length）
drfreeze の関数を差し替えて使う。drfreeze.py が録音に使われている間に作った形で、drfreeze.py の中身は変えていない。
"""
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arfreeze as af  # noqa: E402
import drfreeze as dr  # noqa: E402
import modfit as mf  # noqa: E402

EARLY = [0.002, 0.003, 0.004, 0.005, 0.006, 0.008, 0.010, 0.0125, 0.015, 0.0175, 0.020, 0.025]
_PLAN = {}


def fast_truth(seed, k):
    """速い減衰の確かめの音色。キャリアは AR 7〜9・12〜15、DR 5〜12、SL 1〜4、KSR・EGT・RR 0〜4 が乱数。モジュレータは平らで値は乱数"""
    rng = random.Random(f"drearly-{seed}-{k}")
    return dict(mf.HOLD_BASE, **{"C.ML": rng.choice(mf.MULTS), "M.ML": rng.choice(mf.MULTS), "M.FB": rng.randrange(8),
                                 "M.DM": rng.randrange(2), "C.DC": rng.randrange(2), "M.TL": rng.randrange(8, 41),
                                 "C.AR": rng.choice([7, 8, 9, 12, 13, 14, 15]), "C.DR": rng.randrange(5, 13),
                                 "C.SL": rng.randrange(1, 5), "C.KR": rng.randrange(2), "C.KSL": rng.randrange(4),
                                 "C.EG": rng.randrange(2), "C.RR": rng.randrange(0, 5)})


def measure_sched(x, rate, plan, shift):
    """{(音色, ブロック): {予定のキーオンから替えるまでの秒: 減衰 dB}}"""
    out, refs = {}, {}
    for i, b, ts, t in plan:
        if ts is None:
            refs[(i, b)] = dr.level_db(x, rate, t + dr.REF_HOLD + shift)
    for i, b, ts, t in plan:
        if ts is None:
            continue
        out.setdefault((i, b), {})[ts] = round(refs[(i, b)] - dr.level_db(x, rate, t + ts + dr.AFTER + shift), 3)
    return out, 0


def notes_by_ref_length(x, rate, nominal):
    """hw_notes_at の代わり。ほぼ同じ長さの音（早い点の 12 音）が等間隔に並ぶと、hw_notes_at の当てはめが 1 音ずれた候補を選ぶ（実チップの
    h1 の 2 本で、ずれ −0.116 秒）。最初の音は 2ms で止めるので、アタックの遅い音色では無音になり、録音の最初の音の頭も使えない。
    探り音色だけの音は 0.5 秒鳴り、早い点の音は約 0.36 秒で離れるので、探り音色だけの音が頭・0.45 秒で鳴っていて 0.6 秒で止んでいる数で候補を
    数える。drfreeze.main は探り音色だけの音の終わりからずれを取るので、どの音も (頭, 頭 + REF_HOLD) を返す"""
    heads, on, w = af.onsets(x, rate)
    refs = [t for i, b, ts, t in _PLAN["plan"] if ts is None]

    def is_on(t):
        k = int(round(t * rate / w))
        return 0 <= k < len(on) and bool(on[k])

    # 候補は、録音のどの音の頭を最初の探り音色だけの音とみなすか。アタックの遅い音色では最初の数音が無音で、曲の最初の音と録音の最初の
    # 音の頭は組にならない（実チップの音色 1 で、45ms 外れた候補を選んだ）
    # 曲はブロックごとに同じ並びを繰り返すので、1 ブロック分ずらした候補でも探り音色だけの音どうしが重なる。曲の最初の音が録音の 0 秒より後、
    # 最後の音が録音の終わりより前に来る候補だけを使う（1 ブロック分ずらすと、どちらかのブロックが録音の外に出る）
    end = len(on) * w / rate
    scores = {}
    for h in heads:
        s = round(float(h - refs[0]), 3)
        if nominal[0] + s < 0 or nominal[-1] + s + dr.REF_HOLD > end:
            continue
        scores[s] = sum(is_on(t + s + 0.01) and is_on(t + s + 0.45) and not is_on(t + s + 0.6) for t in refs)
    if not scores:
        raise SystemExit("no shift keeps the song inside the recording")
    best = max(scores.values())
    if best < len(refs):
        raise SystemExit(f"no shift fits all {len(refs)} reference notes (best {best})")
    # 探り音色だけの音の長さに合う候補が複数あるときは（実チップの音色 1・12・14 で、約 −0.2 秒の候補も合った）、どの音でも予定の 2ms 前から
    # 40ms 後までに音の頭がある数で選ぶ。アタックの遅い音（AR 7）は頭が数十 ms 遅れて見つかるので、遅れる側だけ広く取る。遅い点の音は間隔が
    # 数十〜数百 ms ずつ違うので、音をずらした候補は数が減る
    fits = [s for s, v in scores.items() if v == best]
    hits = {s: sum(bool(np.any((heads >= t + s - 0.002) & (heads <= t + s + 0.04))) for t in nominal) for s in fits}
    coarse = max(fits, key=lambda s: hits[s])
    print(f"head matches {sorted(hits.values(), reverse=True)[:3]} of {len(nominal)} notes", flush=True)
    # 探り音色だけの音は AR 15 で頭が鋭いので、その頭の中央値でずれを詰める
    near = [float(heads[np.argmin(np.abs(heads - (t + coarse)))] - t) for t in refs]
    near = [d for d in near if abs(d - coarse) < 0.06]
    shift = float(np.median(near))
    print(f"shift {shift:.4f} s (coarse {coarse:.3f}; {sum(v == best for v in scores.values())} candidates fit all "
          f"{len(refs)} reference notes; reference onsets {' '.join(f'{d - shift:+.4f}' for d in near)})", flush=True)
    return [(t + shift, t + shift + dr.REF_HOLD) for t in nominal]


def install():
    """drfreeze の替える時刻・確かめの音色・測り方・時刻合わせを、この形に差し替える（drmatch も使う）"""
    if getattr(dr, "_drearly", False):
        return
    dr._drearly = True
    dr.CURVE_TS = EARLY + dr.CURVE_TS
    dr.cr_truth = fast_truth
    song = dr.song

    def song_capture(voices):
        sg, plan = song(voices)
        _PLAN["plan"] = plan
        return sg, plan

    dr.song = song_capture
    dr.measure = measure_sched
    dr.mf.hw_notes_at = notes_by_ref_length


if __name__ == "__main__":
    install()
    sys.exit(dr.main())
