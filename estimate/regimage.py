"""推定した値（estimate/values/*.json）から、ユーザー音色のレジスタ 00h〜07h の 8 バイトを作る。

    py estimate/regimage.py dump V.json [V.json ...]
    py estimate/regimage.py apply V.json FIT.json [FIT.json ...]
    py estimate/regimage.py readme README.md V.json [V.json ...]
    py estimate/regimage.py export OUTDIR V.json [V.json ...]

values は {番号: {欄: 値 | 候補の並び | null}}。候補の並びは「音で区別できない」か「まだ絞れていない」値、null は測れていない欄。
dump・readme・export は、音で区別できない値の中で、8 バイトを 00h から順に比べて最も小さいものを選ぶ（区別できない値の中で 8 バイトが最も小さいものを選ぶ規則）。欄はそれぞれ別のビットなので、
欄ごとに最も小さい値を取ればよい。絞れていない欄のある音色には、その欄の名前を付けて出す。鳴らし通した音では効かない欄（INERT。SL 0 の音色の DR など）も、音の途中でその音色に替えたときには効くので、
values の値のまま書く。
apply は voicefit.py fit の結果の groups（sweep の結果なら、振った欄と区別できない組）を values に書き戻す。区別できない組は、values で前に狭まっていた値と重なるものだけを使う。的と区別できない組（例えば AR と KSR）が複数あれば、8 バイトで最も小さい組の値を
欄に入れ、残りの組は音色の "ties" に [[欄, …], [[値, …], …]] の形で残す（欄ごとに最小を取ると、区別できない組に無い値の組み合わせになりうる）。
check の結果を渡すと、合っていれば、まだ候補の並びで残っている欄のうち、1 段ずらすと外れた欄をその値に決める。
確かめの点は音色の "check" に残す。readme は、README.md の <!-- dump:begin --> と <!-- dump:end --> の間を、チップごとの表に書き換える（表は手で直さない）。
dump は、ties のある音色に、その欄の名前を「同じに聞こえる値あり」として付ける。
export は、README の表と同じ 8 バイトと状態を、チップごとの JSON（OUTDIR/チップ名.json）に書く。形は STATE_CODES と export の中のとおり。
rhythm.json はリズムの 3 組（BD、HH/SD、TOM/CYM。ch6〜8 に 1 組ずつ）で、番号の代わりに組の名前を使う。3 チップ（YM2413B・YMF281・YM2423）で同じ値だったので 1 つだけ置く。
音に使われない欄は "unused" に並べ、値は 0。readme は、リズムの表を <!-- rhythm:begin --> と <!-- rhythm:end --> の間に書く。チップの表は、引数の順によらず CHIP_NAMES の順に並べる。
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import opllpatch as op  # noqa: E402

# 鳴らし通した音で区別できない組の規則。(欄の値を見る関数, 0 にする欄)。MULT の 11・13・15 は 10・12・14 と同じ倍率で、こちらは音の途中で替えても同じ
INERT = [(lambda v, o: v[f"{o}.SL"] == 0, "DR"), (lambda v, o: v[f"{o}.DR"] == 0 and v[f"{o}.EG"] == 0 and v[f"{o}.RR"] == 0, "SL")]
MULT_SAME = {11: 10, 13: 12, 15: 14}
CHECK_OK = 1.5                       # voicefit.ACCEPT の実チップの値


def smallest(entry, inert=INERT):
    """(鳴らし通した音で同じ値の中で最も小さいもの, 絞れていない欄の名前)。inert は、鳴らし通した音では効かない欄の規則"""
    v, loose = {}, []
    for name in op.FIELDS:
        x = entry.get(name)
        if x is None or isinstance(x, list) and len(x) != 1:
            loose.append(name)
        v[name] = 0 if x is None else (min(x) if isinstance(x, list) else x)
    for o in ("M", "C"):
        v[f"{o}.ML"] = MULT_SAME.get(v[f"{o}.ML"], v[f"{o}.ML"])
        for test, field in inert:
            if test(v, o) and not any(f"{o}.{n}" in loose for n in ("SL", "DR", "EG", "RR") if n != field):
                v[f"{o}.{field}"] = 0
                if f"{o}.{field}" in loose:
                    loose.remove(f"{o}.{field}")
    return v, loose


def image(entry):
    """(表に書き、チップに書き込む値, 絞れていない欄の名前)。音の途中で音色を替えると、鳴らし通した音では効かない欄も効くので、INERT の規則で 0 にしない"""
    return smallest(entry, ())


def order(values):
    """番号の順。リズムの組の名前は、書いてある順のまま"""
    return sorted(values, key=int) if all(k.isdigit() for k in values) else list(values)


def dump(paths):
    for path in paths:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        print(f"{Path(path).stem}")
        done = 0
        for k in order(values):
            v, loose = image(values[k])
            done += not loose and "check" in values[k] and values[k]["check"] <= CHECK_OK
            ties = sorted({n for names, _ in values[k].get("ties", []) for n in names})
            print(f"  {k:>2s}: " + " ".join(f"{b:02X}" for b in op.encode(v)) + (f"   未定: {', '.join(loose)}" if loose else "")
                  + (f"   同じに聞こえる値あり: {', '.join(ties)}" if ties else "")
                  + ("" if "check" not in values[k] else f"   確かめ {values[k]['check']:+.1f} dB" + ("（合わない）" if values[k]["check"] > CHECK_OK else "")))
        if Path(path).stem != RHYTHM:
            print(f"  8 バイトが決まり、確かめが合ったもの: {done} / {len(values)}")


def join(groups):
    """groups [(欄の並び, 区別できない値の組の並び)] を、共通の欄の値がそろう組み合わせにまとめる。(欄の並び, 組の並び)"""
    names, rows = [], [[]]
    for g, ok in groups:
        shared = [(names.index(n), i) for i, n in enumerate(g) if n in names]
        new = [i for i, n in enumerate(g) if n not in names]
        rows = [r + [c[i] for i in new] for r in rows for c in ok if all(r[a] == c[i] for a, i in shared)]
        names = names + [g[i] for i in new]
    return names, rows


def write(path, values):
    """値のファイル。1 つの音色を 1 行にする"""
    rows = ",\n".join(f'  "{k}": ' + json.dumps(v) for k, v in values.items())
    Path(path).write_bytes(("{\n" + rows + "\n}\n").encode("utf-8"))


def apply(path, fits, log=print):
    path = Path(path)
    values = json.loads(path.read_text(encoding="utf-8"))
    for f in fits:
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        entry = values[str(r["patch"])]
        if "moves" in r:
            entry["check"] = round(r["over"], 1)
            if not r.get("matches"):
                log(f"{path.stem} {r['patch']}: check が合っていない（{r['over']:+.1f} dB）")
                continue
            near = {n for n, _ in r["same"]}
            fixed = [n for n in op.FIELDS if not isinstance(entry[n], int) and n not in near and any(m[0] == n for m in r["moves"])]
            entry.update({n: r["voice"][n] for n in fixed})
            log(f"{path.stem} {r['patch']}: check が合った" + (f"。{', '.join(f'{n}={entry[n]}' for n in fixed)}" if fixed else "")
                + (f"; 1 段違いが見えない欄: {', '.join(sorted(near))}" if near else ""))
            continue
        found = r.get("groups") or ([{"names": r["names"], "ok": r["ok"]}] if "names" in r else [])     # fit か sweep の結果
        empty = [g["names"] for g in found if not g["ok"]]
        groups = [(g["names"], g["ok"]) for g in found if g["ok"]]
        if not groups or r.get("over", 0) > CHECK_OK:
            log(f"{path.stem} {r['patch']}: 一致していない。変えない")
            continue
        if empty:
            # 最後の値に着く前に振った組は、空のことがある（YM2423 の 10 の M.TL。後で確かめが値を決めた）
            log(f"{path.stem} {r['patch']}: 合う値の無かった組 {empty} は書かない")
        names, rows = join(groups)
        if not rows:
            log(f"{path.stem} {r['patch']}: 組ごとの結果がそろわない。変えない")
            continue
        # 区別できない組は、その録音で見分けられなかったというだけなので、ほかの読み方で狭まっている値（values の数か候補の並び）と
        # 重なる組に絞る。重ならなければ食い違いとして書かない
        before = values_of = {n: entry[n] for n in names}
        keep = [c for c in rows if all(values_of[n] is None or (c[i] == values_of[n] if isinstance(values_of[n], int) else c[i] in values_of[n])
                                       for i, n in enumerate(names))]
        if not keep:
            log(f"{path.stem} {r['patch']}: 前の値 {before} と食い違う。変えない")
            continue
        rows = keep
        groups = [(g, [c for c in ok if any(all(c[j] == row[names.index(m)] for j, m in enumerate(g)) for row in rows)]) for g, ok in groups]
        settled = {n: (x if isinstance(x, int) else 0) for n, x in entry.items() if n in op.FIELDS}
        pick = min(rows, key=lambda c: op.encode(dict(settled, **dict(zip(names, c)))))
        changed = {n: v for n, v in zip(names, pick) if entry[n] != v}
        entry.update(zip(names, pick))
        # 1 通りに決まった欄は ties に残さない
        ties = []
        for g, ok in groups:
            live = [i for i in range(len(g)) if len({c[i] for c in ok}) > 1]
            item = [[g[i] for i in live], sorted({tuple(c[i] for i in live) for c in ok})]
            # 欄の重なる組（M.DR × M.KR と M.DR だけ）が同じ同点を残すことがある（VRC7 の 6）
            if live and item not in ties:
                ties.append(item)
        # 今回振った欄の同点だけを差し替え、ほかの欄の同点は残す。全部を消すと、LFO の欄だけの振りを後から書き戻したときに、
        # 前の fit の同点が消えた（VRC7 の 6）
        kept = [t for t in entry.get("ties", []) if not set(t[0]) & set(names)]
        entry.pop("ties", None)
        if kept + ties:
            entry["ties"] = kept + ties
        log(f"{path.stem} {r['patch']}: " + (", ".join(f"{n}={v}" for n, v in changed.items()) or "変わらない")
            + ("; 同じに聞こえる組: " + "; ".join(f"{'・'.join(n)} {len(c)} 通り" for n, c in ties) if ties else ""))
    write(path, values)


CHIP_NAMES = {"ym2413b": "YM2413B", "ymf281": "YMF281", "ym2423": "YM2423", "vrc7": "VRC7"}
BEGIN, END = "<!-- dump:begin -->", "<!-- dump:end -->"
RHYTHM, RHYTHM_BEGIN, RHYTHM_END = "rhythm", "<!-- rhythm:begin -->", "<!-- rhythm:end -->"
# README の読み手向けの欄の名前（opllpatch の名前は道具の中だけの略号）
PART = {"M": "モジュレータ", "C": "キャリア"}
FIELD = {"AM": "AM", "PM": "VIB", "EG": "EGT", "KR": "KSR", "ML": "MULT", "KSL": "KSL", "TL": "TL", "DC": "波形", "DM": "波形", "FB": "FB",
         "AR": "AR", "DR": "DR", "SL": "SL", "RR": "RR"}
# 実チップが無く、模型（Nuked-OPLL）の描画を的にしたチップ
MODEL_ONLY = {"vrc7"}
# 状態の名前（README の表）と、export の JSON の値
STATE_CODES = {"確定": "confirmed", "確かめ前": "not_checked", "確かめで外れる": "check_failed", "未定": "undetermined"}
RHYTHM_CHANNEL = {"BD": 6, "HH/SD": 7, "TOM/CYM": 8}


def label(name):
    o, f = name.split(".")
    return f"{PART[o]}の {FIELD[f]}"


def state_of(entry):
    """(8 バイト, 状態の名前, 未定の欄, 同じに聞こえる値のある欄)。README の表と export で同じ判定を使う"""
    v, loose = image(entry)
    ties = sorted({n for names, _ in entry.get("ties", []) for n in names})
    if loose:
        state = "未定"
    elif entry.get("check", 0) > CHECK_OK:
        state = "確かめで外れる"
    elif "check" not in entry:
        state = "確かめ前"
    else:
        state = "確定"
    return op.encode(v), state, loose, ties


def readme_tables(paths):
    out = []
    for path in paths:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        name = CHIP_NAMES.get(Path(path).stem, Path(path).stem)
        out += [f"### {name}", "", "| 番号 | 00h | 01h | 02h | 03h | 04h | 05h | 06h | 07h | 状態 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for k in sorted(values, key=int):
            regs, state, loose, ties = state_of(values[k])
            if loose:
                state += ": " + "、".join(label(n) for n in loose)
            elif state == "確定" and ties:
                state += f"（同じに聞こえる値の中で最小: {'、'.join(label(n) for n in ties)}）"
            cells = " | ".join(f"`{b:02X}`" for b in regs)
            out.append(f"| {int(k)} | {cells} | {state} |")
        out.append("")
    return "\n".join(out)


def export(outdir, paths):
    """チップごとの JSON を書く。欄の名前は opllpatch の略号（M・C の後に欄）で、説明は書き出した先の README に置く"""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        stem = Path(path).stem
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if stem == RHYTHM:
            sets = []
            for k in order(values):
                regs, _, loose, ties = state_of(values[k])
                if loose:
                    raise SystemExit(f"{path} {k}: 未定の欄がある: {', '.join(loose)}")
                sets.append({"name": k, "channel": RHYTHM_CHANNEL[k], "registers": " ".join(f"{b:02X}" for b in regs),
                             "same_sounding": ties, "unused": values[k].get("unused", [])})
            doc = {"chips": [CHIP_NAMES[c] for c in CHIP_NAMES if c not in MODEL_ONLY], "source": "real chip", "sets": sets}
        else:
            patches = []
            for k in sorted(values, key=int):
                regs, state, loose, ties = state_of(values[k])
                patches.append({"number": int(k), "registers": " ".join(f"{b:02X}" for b in regs), "status": STATE_CODES[state],
                                "same_sounding": ties, "undetermined": loose, "check_db": values[k].get("check")})
            doc = {"chip": CHIP_NAMES.get(stem, stem), "source": "model (Nuked-OPLL)" if stem in MODEL_ONLY else "real chip", "patches": patches}
        rows = json.dumps(doc, ensure_ascii=False, indent=1)
        (outdir / f"{stem}.json").write_bytes((rows + "\n").encode("utf-8"))
        print(outdir / f"{stem}.json")


def rhythm_table(path):
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    out = ["| 組 | 00h | 01h | 02h | 03h | 04h | 05h | 06h | 07h |", "|---|---|---|---|---|---|---|---|---|"]
    for k in order(values):
        v, loose = image(values[k])
        if loose:
            raise SystemExit(f"{path} {k}: 未定の欄がある: {', '.join(loose)}")
        out.append(f"| {k} | " + " | ".join(f"`{b:02X}`" for b in op.encode(v)) + " |")
    return "\n".join(out)


def readme(target, paths):
    target = Path(target)
    text = target.read_bytes().decode("utf-8")
    names = list(CHIP_NAMES)
    chips = sorted((p for p in paths if Path(p).stem != RHYTHM), key=lambda p: names.index(Path(p).stem) if Path(p).stem in names else len(names))
    parts = [(BEGIN, END, readme_tables(chips))] if chips else []
    parts += [(RHYTHM_BEGIN, RHYTHM_END, "\n" + rhythm_table(p) + "\n") for p in paths if Path(p).stem == RHYTHM]
    for begin, end, body in parts:
        a, b = text.index(begin) + len(begin), text.index(end)
        text = text[:a] + "\n" + body + "\n" + text[b:]
    target.write_bytes(text.encode("utf-8"))


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="推定した値からレジスタイメージのダンプを作る")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("values", nargs="+")
    r = sub.add_parser("readme")
    r.add_argument("target")
    r.add_argument("values", nargs="+")
    a = sub.add_parser("apply")
    a.add_argument("values")
    a.add_argument("fits", nargs="+")
    e = sub.add_parser("export")
    e.add_argument("outdir")
    e.add_argument("values", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "dump":
        dump(args.values)
    elif args.cmd == "readme":
        readme(args.target, args.values)
    elif args.cmd == "export":
        export(args.outdir, args.values)
    else:
        apply(args.values, args.fits)
    return 0


if __name__ == "__main__":
    sys.exit(main())
