"""録音から欄を読む道具の結果（JSON）を集めて、値のファイル 1 つにまとめる。欄を選ぶのは録音の読みだけで、表の値は見ない。

    py estimate/assemble.py make OUT.json --takes D1,D2[,...] [--model]
    py estimate/assemble.py check V.json --takes D1,D2[,...] [--model]

D1・D2 は 1 回の録音の結果を置いたフォルダ。中のファイルは次の名前で探し、無いものは飛ばす（一部の音色だけのファイルでもよい）。

    b0.json    b0fit.py rom              rom.json    modfit.py rom
    sl.json    slfreeze.py rom           dr.json     drfreeze.py rom        rr.json    rrfit.py rom
    ksl.json   kslswitch.py run          mksl.json   modfit.py romksl
    lfo.json   lfofit.py rom             lfod.json   lfofit.py romdecay
    sw4.json   modfit.py romksl --switch-in 0.1 --primer-msl 4 --primer-csl 3
    cksl.json  switchread.py cksl        lfosw.json  switchread.py lfodecay
    hidden.json  hiddeneg.py all

make の規則:
- 読み 1 つを「欄の組が取りうる値の集合」とする。答えの出た回が 2 回以上あり、その全部に共通の値が残ったときだけ使う（--model は 1 回でよい。模型は何度描いても
  同じ音）。3 回目に一部だけを録り直したフォルダも、そのまま並べられる。b0 と rom は同じ欄の読みなので、合わせて数える
- 集合を全部重ねる。1 つに絞れた欄は値、いくつか残った欄は候補の並び、読みの無い欄は null
- hidden.json の読みを先に置く。それと食い違う読みは使わない。ほかの読みどうしが食い違ったら、どちらが正しいかはここでは分からないので両方とも使わない。
  使わない読みは、同じ道具がその音色で出したほかの欄ごと外し、名前を画面に出す
- 音の途中で音色を替えた録音の 3 つ（sw4・lfosw・cksl）は、ほかの読みで欄の決まった音色を対照にする。対照と同じだった音色の数が、食い違った数より多くなければ、
  その道具の結果は全部の音色で使わない
- 音で区別できない組は 1 つにする。モジュレータの EGT 1 は EGT 0・RR 0、キャリアの「EGT 0・RR 0 か EGT 1・RR 7」は EGT 0・RR 0（--model では、標本ごとの比べで
  分かれるので並べて残す）

check は、波形の比べで埋めた後の値が、hidden.json の読みの全部に入っているかを見る。入っていない欄か、まだ決まっていない欄があれば、名前を出して終了コード 1 で終わる。
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import regimage as ri  # noqa: E402

PATCHES = range(1, 16)
LFO = ("C.AM", "C.PM", "M.AM", "M.PM")
SWITCHED = ("sw4", "lfosw", "cksl")
HIDDEN = "hidden"


def pairs(rows):
    return {tuple(r) for r in rows}


def held(rate):
    """持続の段の速さから (EGT, RR) の組。速さ 0 は、EGT 1（RR はどれでも）か、EGT 0・RR 0"""
    return {(0, rate)} | ({(1, r) for r in range(16)} if rate == 0 else set())


def read_voice(path, k):
    s = mf.decided_sets([str(path)], k)
    if s is None or s[0] is None:
        return []
    return [(("C.ML", "M.ML"), {tuple(s[0])})] + [((n,), {(v,) for v in values}) for n, values in zip(("M.FB", "M.DM", "C.DC"), s[1:])]


def read_sl(e):
    return [(("C.SL",), {(e["sl"],)})] if e["sl"] is not None else []


def read_dr(e):
    out = [(("C.DR", "C.KR"), pairs(e["dr"]))] + read_sl(e)
    if e["sustain"] == "stop":
        out.append((("C.EG", "C.RR"), held(0)))
    elif isinstance(e["sustain"], list):
        out.append((("C.EG", "C.RR", "C.KR"), {(0, r, kr) for r, kr in e["sustain"]}))
    return out


def read_rr(e):
    """離した後の速さは、EGT 1 なら RR、EGT 0 なら RR によらず 7"""
    r = e["result"]
    if r["kind"] not in ("decided", "set"):
        return []
    return [(("C.EG", "C.RR", "C.KR"), {(1, rr, kr) for rr, kr in r["pairs"]} | {(0, any_rr, kr) for rr, kr in r["pairs"] if rr == 7 for any_rr in range(16)})]


def read_ksl(e):
    return [(("C.KSL",), {(t["best"],)}) for t in e["takes"] if not t["tie"]]


def common_ksl(e):
    return set.intersection(*[set(v) for v in e["result"].values()]) if e.get("result") else set()


def read_mksl(e):
    s = common_ksl(e)
    return [(("M.KSL",), {(v,) for v in s})] if len(s) == 1 else []


READERS = {
    "sl": read_sl, "dr": read_dr, "rr": read_rr, "ksl": read_ksl, "mksl": read_mksl,
    "lfo": lambda e: [(LFO, pairs(e["ok"]))], "lfod": lambda e: [(LFO, pairs(e["ok"]))],
    "sw4": lambda e: [(("M.KSL",), {(v,) for v in common_ksl(e)})], "lfosw": lambda e: [(LFO, pairs(e["ok"]))],
    "cksl": lambda e: [(("C.KSL",), {(v,) for v in e["ksl"] or []})],
}


def read_hidden(e, part):
    """hiddeneg.py all の、演算子 1 つの結果"""
    out = []

    def add(what, names, values):
        out.append((f"{HIDDEN} {what}", tuple(f"{part}.{n}" for n in names), set(values)))
    if e["rom"]:
        add("rom", ("DR", "KR", "SL", "EG", "RR"), [(dr, kr, sl, *q) for dr, kr, sl, rate in e["rom"] for q in held(rate)])
    if e["fast"]:
        add("fast", ("DR", "KR", "SL"), [(*q, sl) for q in e["fast"][0] for sl in e["fast"][1]])
    for what, name in (("edge", "DR"), ("sl", "SL"), ("deep", "SL")):
        if e[what]:
            add(what, (name,), [(v,) for v in e[what]])
    if e["hold"]:
        # 速さ 0 では KSR は効かない
        add("hold", ("EG", "RR", "KR"), [(*q, kr) for rate, k in e["hold"] for q in held(rate) for kr in ((0, 1) if rate == 0 else (k,))])
    if e["attack"]:
        add("attack", ("AR", "KR"), pairs(e["attack"]))
    return out


def patch_of(e):
    for key in ("patch", "key"):
        if isinstance(e.get(key), int):
            return e[key]
    name = e.get("name", "")
    return int(name.split()[1]) if name.startswith("patch ") else None


def load(folders):
    """[{道具: JSON}, …]。hidden 以外は {音色: 結果} にする。b0 と rom は道具の関数がファイルから読むのでパスのまま"""
    out = []
    for d in folders:
        take = {}
        for name in ("b0", "rom", HIDDEN, *READERS):
            p = d / f"{name}.json"
            if not p.exists():
                continue
            doc = json.loads(p.read_text(encoding="utf-8")) if name not in ("b0", "rom") else p
            take[name] = {patch_of(e): e for e in doc} if name in READERS else doc["ops"] if name == HIDDEN else doc
        if not take:
            raise SystemExit(f"{d}: no result to read")
        out.append(take)
    return out


def agreed(answers, need):
    """[(道具, 欄, 集合), …] を道具と欄ごとに重ねる。空の集合は答えの出なかった回"""
    by = {}
    for tool, names, values in answers:
        if values:
            by.setdefault((tool, names), []).append(values)
    common = {key: set.intersection(*sets) for key, sets in by.items() if len(sets) >= need}
    return [(tool, names, values) for (tool, names), values in common.items() if values]


def readings(takes, k, need):
    """音色 k の読み。(hidden の読み, ふつうの読み, 音の途中で替えた録音の読み)"""
    deep, plain, switched = [], [], []
    for take in takes:
        for part in "CM":
            e = take.get(HIDDEN, {}).get(f"{k}{part}")
            deep += read_hidden(e, part) if e else []
        for name in ("b0", "rom"):
            plain += [("b0/rom", *q) for q in read_voice(take[name], k)] if name in take else []
        for name, read in READERS.items():
            if k in take.get(name, {}):
                (switched if name in SWITCHED else plain).extend((name, *q) for q in read(take[name][k]))
    return agreed(deep, need), agreed(plain, need), agreed(switched, need)


def narrow(items):
    """読みを全部重ねた、欄ごとの候補。食い違って空になれば None"""
    dom = {n: set(range(op.size(n))) for n in op.FIELDS}
    live = [(names, set(values)) for _, names, values in items]
    while True:
        before = sum(map(len, dom.values()))
        for i, (names, values) in enumerate(live):
            values = {t for t in values if all(v in dom[n] for v, n in zip(t, names))}
            if not values:
                return None
            live[i] = (names, values)
            for j, n in enumerate(names):
                dom[n] = {t[j] for t in values}
        if sum(map(len, dom.values())) == before:
            return dom


def shown(item):
    tool, names, values = item
    return f"{tool} {'/'.join(names)} {sorted(values)[:4]}{' ...' if len(values) > 4 else ''}"


def merge(deep, others, log):
    """hidden の読みに、ほかの読みを 1 つずつ重ねる。食い違ったものを外した、使う読みの並び"""
    if narrow(deep) is None:
        raise SystemExit("the hiddeneg.py readings contradict each other: " + "; ".join(shown(q) for q in deep))
    used, gone = [], set()
    for item in others:
        if item[0] in gone or narrow(deep + used + [item]) is not None:
            used += [item] if item[0] not in gone else []
            continue
        if narrow(deep + [item]) is None:
            gone.add(item[0])
            log(f"{shown(item)} does not fit hiddeneg.py; not used")
        else:
            foes = [u for u in used if narrow(deep + [u, item]) is None] or [u for u in used if narrow(deep + [w for w in used if w is not u] + [item]) is not None]
            gone |= {item[0]} | {u[0] for u in foes}
            log(f"{shown(item)} and {', '.join(shown(u) for u in foes)} contradict each other; neither is used")
        used = [u for u in used if u[0] not in gone]
    return deep + used


def trusted(plain, switched, log):
    """対照と同じだった音色の数が、食い違った数より多い道具の名前。plain・switched は {音色: 読みの並び}"""
    out = set()
    for tool in SWITCHED:
        same, clash = [], []
        for k, items in switched.items():
            dom = narrow(plain[k])
            for item in (q for q in items if q[0] == tool):
                if narrow(plain[k] + [item]) is None:
                    clash.append(k)
                elif all(len(dom[n]) == 1 for n in item[1]):
                    same.append(k)
        if any(q[0] == tool for items in switched.values() for q in items):
            log(f"{tool}: same as the other readings in {same}, different in {clash}" + ("" if len(same) > len(clash) else "; not used"))
        if len(same) > len(clash):
            out.add(tool)
    return out


def row_of(items, model):
    """値のファイルの 1 行。値・候補の並び・null"""
    dom = narrow(items)
    for part, same in (("M", {(0, 0)} | {(1, r) for r in range(16)}), ("C", set() if model else {(0, 0), (1, 7)})):
        names = (f"{part}.EG", f"{part}.RR")
        open_pairs = {(eg, rr) for eg in dom[names[0]] for rr in dom[names[1]] if narrow(items + [("", names, {(eg, rr)})]) is not None}
        if (0, 0) in open_pairs and open_pairs <= same:
            dom[names[0]], dom[names[1]] = {0}, {0}
    return {n: next(iter(v)) if len(v) == 1 else None if len(v) == op.size(n) else sorted(v) for n, v in dom.items()}


def make(takes, need, model, log):
    parts = {k: readings(takes, k, need) for k in PATCHES}
    plain = {k: merge([], p[1], lambda t: None) for k, p in parts.items()}
    good = trusted(plain, {k: p[2] for k, p in parts.items()}, log)
    values = {}
    for k, (deep, base, switched) in parts.items():
        items = merge(deep, base + [q for q in switched if q[0] in good], lambda t, k=k: log(f"{k}: {t}"))
        values[str(k)] = row_of(items, model)
        left = {n: v for n, v in values[str(k)].items() if not isinstance(v, int)}
        log(f"{k}: {len(op.FIELDS) - len(left)} of {len(op.FIELDS)} fields decided; open: "
            + (" ".join(n + ("" if v is None else str(v).replace(" ", "")) for n, v in left.items()) or "none"))
    log(f"{sum(isinstance(v, int) for row in values.values() for v in row.values())} of {len(op.FIELDS) * len(values)} fields decided")
    return values


def misfits(values, takes, need):
    """hidden の読みに入っていない所の説明の並び"""
    out = []
    for k in PATCHES:
        row = values[str(k)]
        left = [n for n in op.FIELDS if not isinstance(row[n], int)]
        if left:
            out.append(f"{k}: not decided yet: {' '.join(left)}")
        for item in readings(takes, k, need)[0]:
            now = tuple(row[n] for n in item[1])
            if not set(item[1]) & set(left) and now not in item[2]:
                out.append(f"{k}: {'/'.join(item[1])} is {now}, not in {shown(item)}")
    return out


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="録音から読んだ結果を、値のファイルにまとめる")
    ap.add_argument("cmd", choices=("make", "check"))
    ap.add_argument("values")
    ap.add_argument("--takes", required=True, help="1 回の録音の結果を置いたフォルダ（, で並べる）")
    ap.add_argument("--model", action="store_true", help="模型の描画の結果。1 回だけでよい")
    args = ap.parse_args(argv)
    takes = load([Path(d) for d in args.takes.split(",")])
    need = 1 if args.model else 2
    if len(takes) < need:
        ap.error("two takes are needed (or --model)")
    path = Path(args.values)
    if args.cmd == "check":
        bad = misfits(json.loads(path.read_text(encoding="utf-8")), takes, need)
        print("\n".join(bad) or "every value fits the hiddeneg.py readings")
        return 1 if bad else 0
    if path.exists():
        # 波形の比べで埋めた値が入っていることがある
        ap.error(f"{path} exists; give a new name")
    values = make(takes, need, args.model, print)
    ri.write(path, values)
    return 0


if __name__ == "__main__":
    sys.exit(main())
