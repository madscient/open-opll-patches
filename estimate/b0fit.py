"""TEST の b0 を立てた音を、TL 0 で平らなユーザー音色の描画と突き合わせ、MULT の組・FB・DM・DC を当てる。

    py estimate/b0fit.py grid --engine DLL                                                        # 候補を描いて GRID_CACHE に置く（重い）
    py estimate/b0fit.py truth --seed S --truths 1,...,12 --engine DLL [--port P --device N --out REC.wav] [--json OUT]
    py estimate/b0fit.py rom --engine DLL --port P --device N --out REC.wav [--patches 1,...,15] [--json OUT]

b0 は全部の演算子の KSL・TL・AM・エンベロープの減衰を消す（実チップで確かめた）。キーオンと同じ時刻に 0Fh を 03h（b0 と、LFO を
止める b1）にすると、キーオンから先は、音色の MULT・FB・DM・DC だけが残った、TL 0 で平らなユーザー音色と同じ音になる。候補はその音
（modfit.song_vectors。キーオンから modfit.MEASURE 秒の窓）で、TL を探さないので、全部の組（13 × 13）・FB・DM・DC の 5408 個を描いて比べる
（4 段の粗い段は通さない）。窓は候補と同じく音の頭から MEASURE 秒と、そこから 24.9kHz の折り返しのうなりの周期（modfit.BEAT）ずつ後ろに置き、
うなりの位相をそろえる。
ただし、減衰の値が最も深い所（0x7F）に着いた演算子は、b0 でも黙る（Nuked-OPLL の eg_silent）。キャリアが黙れば音が消え、モジュレータが
黙ればキャリアだけの音になる。モジュレータが黙った候補（モジュレータの AR 0）を C.MULT・DC ごとに足し、それに合う窓はモジュレータの値を
決めない（mod_unseen）。rom の JSON は modfit rom と同じ形で、modfit.decided_sets で読める。
--switch-in は、キーオンを通さずに読む形。下ごしらえの音色（PRIMER。モジュレータを AR 15・EGT 1 で 0 の減衰に置く）を F-Num 0 で
キーオンし、PRIME 秒後に、読みたい音色へ替えるのと同時に F-Num を戻す。キーオンで位相は 0 に戻り、F-Num 0 の間は進まないので、替えた時刻から
キーオンと同じ線になる（模型で 8 音色、窓の差 0.001〜0.34）。エンベロープは替えた後も続くので、キーオンで 0x7F に沈み、AR 0 で上がってこない
モジュレータ（YMF281 の 14 の見込み）も b0 で鳴る。
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "harness"))
import hwcheck  # noqa: E402
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import vgm  # noqa: E402
import vgm2wav  # noqa: E402

R = vgm.VGM_RATE
WINDOWS = [mf.MEASURE + i * mf.BEAT for i in range(3)]
HOLD = WINDOWS[-1] + mf.SPAN + 0.05
GAP = 1.0            # 前の音の余韻が、次の音の頭（b0 で一気に最大になる）を探す区間に残らないように
TEST_BASE, TEST_B0 = 0x02, 0x03
ONSET_DROP_DB = 6.0  # 音の頭は、予定の頭のまわりで、1ms ごとの大きさがその区間の最大からこれの内に入った最初の時刻
ONSET_SEARCH = (0.03, 0.35)
# 窓が合うとみなす誤差の上限（modfit.FIT_MAX の 5.0 より厳しい）。答えの当たった音の窓はほとんどが 1.34 以下で、帰還の強い音は窓の誤差が
# 3.5〜4.9 に並び、5.0 の内で集合が正解を外した（模型の b0a1 の 1、組 (12, 6)・FB 6）。最初の窓だけ 2.5〜3.5 になる当たりもある
FIT_MAX = 2.0
GRID_CACHE = ROOT / "out" / "hw" / "modfit" / "b0_grid_block4.npz"
SILENT_CACHE = ROOT / "out" / "hw" / "modfit" / "b0_silent_block4.npz"


def b0_truth(seed, k):
    """確かめに使う乱数のユーザー音色。MULT・FB・DM・DC・TL は modfit.truth_patch と同じ取り方で、エンベロープ・KSL・KSR も乱数にする
    （b0 で消えることと、演算子が黙る場合を確かめに含める）。AM・VIB は切る（b0 は AM を消すが、VIB は消さない）"""
    rng = random.Random(f"b0fit-{seed}-{k}")
    v = dict(mf.HOLD_BASE, **{"C.ML": rng.choice(mf.MULTS), "M.ML": rng.choice(mf.MULTS), "M.FB": rng.randrange(8),
                              "M.DM": rng.randrange(2), "C.DC": rng.randrange(2), "M.TL": rng.randrange(64)})
    for o in ("M", "C"):
        v.update({f"{o}.AR": rng.randrange(8, 16), f"{o}.DR": rng.randrange(16), f"{o}.SL": rng.randrange(16), f"{o}.RR": rng.randrange(16),
                  f"{o}.EG": rng.randrange(2), f"{o}.KR": rng.randrange(2), f"{o}.KSL": rng.randrange(4)})
    return v


# 離すときに ch0 をこのユーザー音色に替え、解放を一瞬で終わらせる。解放の途中でキーオンすると、模型では速さ 12 でいったん沈めてから
# アタックに入り、位相がそろう時刻がキーオンより遅れる。b0 の音は頭から最大なので、頭を基準に置いた窓が候補の窓とずれる（模型の b0m1 で、
# どの窓も誤差が 0 にならず DC を取り違えた）。EGT 1 にするのは、EGT 0 の解放が RR によらず速さ 7 になるため
KILL = dict(mf.HOLD_BASE, **{"C.ML": 1, "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": 0, "M.TL": 63, "M.EG": 1, "C.EG": 1, "M.RR": 15, "C.RR": 15})
PRIMER = mf.SWITCH_PRIMER
PRIME = 0.1


def song(voices, switch_in=False):
    """voices（ユーザー音色の dict か内蔵音色の番号）を ch0 で 1 つずつ鳴らし、キーオンと同じ時刻から HOLD 秒まで b0 を立てる。
    ブロック 4・F-Num 290。ch1〜8 もユーザー音色を使う（b0 で最大の大きさになるが、F-Num 0 で音は出ない）。
    switch_in なら PRIMER を F-Num 0 でキーオンし、PRIME 秒後に替える（返す頭は替えた時刻）"""
    key = (mf.BLOCK << 1) | (mf.FNUM >> 8)
    kill = op.encode(KILL)
    ev = [(0, 0x0F, TEST_BASE), (0, 0x0E, 0x00), (0, 0x10, mf.FNUM & 0xFF), (0, 0x20, key)] + [(0, i, b) for i, b in enumerate(kill)]
    t = mf.HW_LEAD
    starts = []
    for v in voices:
        pre = round((t - 0.1) * R)
        if switch_in:
            ev += [(pre, i, b) for i, b in enumerate(op.encode(PRIMER))] + [(pre, 0x30, 0x00), (pre, 0x10, 0x00), (pre, 0x20, key & ~1)]
            ev += [(round(t * R), 0x20, 0x10 | (key & ~1)), (round(t * R), 0x0F, TEST_B0)]
            t += PRIME
            sw = round(t * R)
            # F-Num を戻すのは音色を替えた後（F-Num 0 の間は位相が進まないので、8 個の書き込みの順で位相がずれない）
            if isinstance(v, dict):
                ev += [(sw, i, b) for i, b in enumerate(op.encode(v))]
            else:
                ev.append((sw, 0x30, v << 4))
            ev += [(sw, 0x10, mf.FNUM & 0xFF), (sw, 0x20, 0x10 | key)]
        else:
            if isinstance(v, dict):
                ev += [(pre, i, b) for i, b in enumerate(op.encode(v))] + [(pre, 0x30, 0x00)]
            else:
                ev.append((pre, 0x30, v << 4))
            ev += [(round(t * R), 0x20, 0x10 | key), (round(t * R), 0x0F, TEST_B0)]
        off = round((t + HOLD + 0.01) * R)
        ev += [(round((t + HOLD) * R), 0x0F, TEST_BASE), (off, 0x20, key)]
        ev += [(off, i, b) for i, b in enumerate(kill)] + [(off, 0x30, 0x00)]
        starts.append(t)
        t += HOLD + GAP
    ev.append((round(t * R), 0x0F, 0x00))
    return mf.write_events(ev, t), starts


NOTE_LEN = WINDOWS[-1] + mf.SPAN + 0.03


def render_vectors(engine, combos):
    """combos（(c, m, fb, dm, dc) は TL 0 で平らな候補、(c, dc) はモジュレータが黙った候補（AR 0 で減衰の値が 0x7F のまま））を 1 本の曲で
    順に描き、音ごとに WINDOWS の窓の線を返す。線の大きさは時間とともに動く音がある（模型の b0m1 の 7 は、0.08 秒の窓で候補と一致し、
    0.324・0.568 秒の窓で 1.4〜1.9 離れた）ので、録音の窓と同じ時刻で描く"""
    key = (mf.BLOCK << 1) | (mf.FNUM >> 8)
    ev = [(0, 0x0F, 0x02), (0, 0x10, mf.FNUM & 0xFF), (0, 0x30, 0x00)]
    t, starts = 0.1, []
    for cb in combos:
        if len(cb) == 2:
            p = dict(mf.HOLD_BASE, **{"C.ML": cb[0], "M.ML": 1, "M.FB": 0, "M.DM": 0, "C.DC": cb[1], "M.TL": 63, "M.AR": 0})
        else:
            p = dict(mf.HOLD_BASE, **{"C.ML": cb[0], "M.ML": cb[1], "M.FB": cb[2], "M.DM": cb[3], "C.DC": cb[4], "M.TL": 0})
        pre = round((t - 0.02) * R)
        ev += [(pre, i, b) for i, b in enumerate(op.encode(p))]
        ev += [(round(t * R), 0x20, 0x10 | key), (round((t + NOTE_LEN) * R), 0x20, key)]
        starts.append(t)
        t += NOTE_LEN + 0.05
    sg = mf.write_events(ev, t)
    rate, left, _ = vgm2wav.render(vgm.read(sg.to_bytes(), "YM2413"), engine, "OPLL", rate=mf.RATE)
    x = np.array(left, dtype=float)
    unit = mf.unit_of(mf.BLOCK)
    return [np.array([mf.line_vector(x, rate, s + a, unit) for a in WINDOWS]) for s in starts]


def render_all(engine, combos):
    """render_vectors を WORKERS 本の曲に分けて、別々のプロセスで描く"""
    from concurrent.futures import ProcessPoolExecutor
    n = max(1, min(mf.WORKERS, len(combos) // mf.CHUNK_MIN))
    parts = [combos[i::n] for i in range(n)]
    out = {}
    with ProcessPoolExecutor(n) as pool:
        for part, vecs in zip(parts, pool.map(render_vectors, [engine] * n, parts)):
            out.update(dict(zip(part, vecs)))
    return out


def load_or_render(path, engine, combos):
    if path.exists():
        z = np.load(path)
        if z["vecs"].ndim == 3 and z["vecs"].shape[1] == len(WINDOWS):
            return {tuple(int(a) for a in k): v for k, v in zip(z["keys"], z["vecs"])}
    g = render_all(engine, combos)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(g)
    np.savez(path, keys=np.array(keys), vecs=np.array([g[k] for k in keys]))
    return g


def grid(engine):
    """({(c, m, fb, dm, dc): 窓ごとの線}, {(c, dc): モジュレータが黙った窓ごとの線})。キャッシュがあれば読む"""
    g = load_or_render(GRID_CACHE, engine, [(c, m, fb, dm, dc) for c in mf.MULTS for m in mf.MULTS for fb in range(8)
                                            for dm in (0, 1) for dc in (0, 1)])
    s = load_or_render(SILENT_CACHE, engine, [(c, dc) for c in mf.MULTS for dc in (0, 1)])
    return g, s


def onsets_at(x, rate, starts):
    """曲の頭の音でずれを 1 つ決め、音ごとに、予定の頭のまわり（ONSET_SEARCH）で 1ms ごとの大きさがその区間の最大から ONSET_DROP_DB の内に
    入った最初の時刻を頭とする。SPFM の台ではキーオンの書き込みが 5〜30ms 遅れることがあり、窓の位置を音ごとに合わせる"""
    w = max(1, int(0.001 * rate))
    k = len(x) // w
    lv = 20 * np.log10(np.sqrt(np.mean(x[:k * w].reshape(k, w) ** 2, axis=1)) + 1e-12)
    found = hwcheck.find_onsets(x, rate)
    if not found:
        return [None] * len(starts)
    shift = found[0] / rate - starts[0]
    out = []
    for t in starts:
        # 区画は w 標本で、49715Hz（模型）では 1ms より短い。秒で 1000 を掛けて区画の番号にすると、後ろの音ほど区間が前にずれる
        a, b = int((t + shift - ONSET_SEARCH[0]) * rate / w), int((t + shift + ONSET_SEARCH[1]) * rate / w)
        seg = lv[max(0, a):b]
        if len(seg) == 0:
            out.append(None)
            continue
        i = int(np.argmax(seg >= seg.max() - ONSET_DROP_DB))
        out.append((max(0, a) + i) * w / rate)
    return out


def fit(vecs, g, s, log):
    """窓ごとの線 vecs を全部の候補と比べる。結果の形は modfit.fit_vectors と同じ（mod_unseen は、モジュレータが黙った候補が最良から
    TIE の内に入ること）"""
    results = []
    for j, v in enumerate(vecs):
        if np.all(np.isnan(v)) or not np.isfinite(np.nanmax(v)):
            results.append({"best": None, "error": math.inf, "next": None, "next_error": math.inf, "fit": False, "error_tl63": None,
                            "mod_unseen": False, "top": []})
            log("      window: no sound")
            continue
        # 候補の並びは modfit と同じ (c, m, fb, dm, dc, TL) の形にする（TL は 0）
        scores = sorted(((mf.distance(v, gv[j]), cb + (0,)) for cb, gv in g.items()), key=lambda q: q[0])
        best_e, best = scores[0]
        nxt = scores[1]
        silent_e, silent_cb = min((mf.distance(v, sv[j]), cb) for cb, sv in s.items())
        unseen = silent_e <= best_e + mf.TIE
        results.append({"best": list(best), "error": best_e, "next": list(nxt[1]), "next_error": nxt[0],
                        "fit": best_e <= FIT_MAX or (unseen and silent_e <= FIT_MAX), "error_tl63": silent_e, "mod_unseen": unseen,
                        "silent_best": list(silent_cb), "top": [[list(cb), e] for e, cb in scores[:mf.KEEP]]})
        log(f"      window: (car MULT, mod MULT, FB, DM, DC, TL) = {best} error {best_e:.2f}; next {nxt[1]} {nxt[0]:.2f}; "
            f"modulator silent (car MULT, DC) = {silent_cb} {silent_e:.2f}"
            + (" -> modulator not seen" if unseen else "") + ("" if results[-1]["fit"] else " -> no candidate fits"))
        if not unseen:
            log(f"        within {mf.TIE}: " + mf.near_text(results[-1]["top"]))
    return results


def note_sets(windows):
    """1 音の、モジュレータの見える合った窓の TIE の内の集合の共通部分（組・FB・DM・DC）。そういう窓が無ければ None。
    合わない窓は飛ばす（内蔵音色の値を出す modfit.decided_sets と同じ規則で答え合わせをする）"""
    sets = None
    for w in windows:
        if w["best"] is None or w["mod_unseen"] or not w["fit"]:
            continue
        q = mf.near_sets(w["top"])
        if q is None:
            continue
        q = [set(map(tuple, q[0]))] + [set(x) for x in q[1:4]]
        sets = q if sets is None else [a & b for a, b in zip(sets, q)]
    return sets


def main(argv=None):
    ap = argparse.ArgumentParser(description="TEST の b0 を立てた音から MULT の組・FB・DM・DC を当てる")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("truth")
    tr.add_argument("--seed", required=True)
    tr.add_argument("--truths", required=True)
    tr.add_argument("--mod-ar0", action="store_true", help="正解のモジュレータを AR 0 にする（キーオンで 0x7F に沈んで黙るモジュレータの確かめ）")
    rm = sub.add_parser("rom")
    rm.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    for p in (tr, rm):
        p.add_argument("--engine", required=True)
        p.add_argument("--port")
        p.add_argument("--device")
        p.add_argument("--out")
        p.add_argument("--json")
        p.add_argument("--switch-in", action="store_true", help="キーオンを通さず、下ごしらえの音から替えて読む（AR 0 で黙るモジュレータ）")
    gr = sub.add_parser("grid", help="候補の線を描いてキャッシュに置く（重い。録音と同時に走らせない）")
    gr.add_argument("--engine", required=True)
    args = ap.parse_args(argv)

    def log(text):
        print(text, flush=True)

    g, s = grid(args.engine)
    if args.cmd == "grid":
        log(f"{len(g)} candidates in {GRID_CACHE}; {len(s)} with the modulator silent in {SILENT_CACHE}")
        return 0
    if args.cmd == "truth":
        ks = [int(q) for q in args.truths.split(",")]
        voices = [dict(b0_truth(args.seed, k), **({"M.AR": 0} if args.mod_ar0 else {})) for k in ks]
    else:
        ks = [int(q) for q in args.patches.split(",")]
        voices = ks
    sg, starts = song(voices, args.switch_in)
    if args.out:
        wav = Path(args.out)
        mf.record_if_needed(sg, wav, args.port, args.device)
        rate, x = hwcheck.read_wav(str(wav))
    else:
        rate, left, _ = vgm2wav.render(vgm.read(sg.to_bytes(), "YM2413"), args.engine, "OPLL", rate=mf.RATE)
        x = np.array(left, dtype=float)
    x = x - np.median(x)
    heads = onsets_at(x, rate, starts)
    out, tally = [], {}
    for k, v, t0, t_plan in zip(ks, voices, heads, starts):
        tv = (v["C.ML"], v["M.ML"], v["M.FB"], v["M.DM"], v["C.DC"]) if isinstance(v, dict) else None
        log(f"truth {k}: {tv}" if tv else f"patch {k}")
        if t0 is None:
            log("    note not found")
            out.append({"patch": k, "windows": []})
            continue
        log(f"    note from {t0:.4f} s; windows from {[round(a, 3) for a in WINDOWS]}")
        res = fit([mf.line_vector(x, rate, t0 + a) for a in WINDOWS], g, s, log)
        e = {"patch": k, "note": [t0, t0 + HOLD], "starts": WINDOWS, "windows": res}
        if tv:
            q = note_sets(res)
            if q is None:
                c = "undecided"
            else:
                inside = tv[:2] in q[0] and tv[2] in q[1] and tv[3] in q[2] and tv[4] in q[3]
                exact = len(q[0]) == 1 and all(len(x) == 1 for x in q[1:])
                c = ("hit" if exact else "set") if inside else "MISS"
            tally[c] = tally.get(c, 0) + 1
            log(f"    -> {c}")
            e["truth"] = list(tv)
            e["check"] = c
        out.append(e)
    if tally:
        log(f"tally {tally}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
