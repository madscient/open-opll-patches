"""値のファイルの空いた欄を、内蔵音色との波形の比べで埋める。voicefit.py の fit・check と widescan.py を、合うまで続けて回す。人は値を選ばない。

    py estimate/fitloop.py V.json --dir D --patches 1,2,... --port P --device N [--rounds 5] [--fit-repeat 3] [--workers 1]

V.json は書き換えるので、写しを渡す。各回の録音・JSON・画面の出力は D に fit1_0・check1_0・wide1_0 …（音色_回）の名前で置く。止まったら同じコマンドで続きから回せる。
同じ値・同じ引数で終わっている回は、走らせずに結果を使い回す。

1 つの音色の流れ:
1. 空いた欄を voicefit.py fit で埋めて書き戻す。合う組が無くても、着いた値から 2 に進む
2. voicefit.py check（ブロック 2・4、1.0 秒）。合えば 5 へ
3. 合わなければ widescan.py。check の 3 つの写しの点の広がりより大きく良くなる欄があれば、いちばん良くなる 1 欄だけをその値に替えて 2 に戻る。空いた欄を広げて
   振り直すと別の谷に入ることがあるので、良くなる欄がある間は広げない
4. 良くなる欄が無いとき。widescan の録音ではいまの値が合っているなら、値でなく録音の揺れを疑い、check を 1 度だけ録り直す。そうでなければ、初めに空いていた欄と
   モジュレータの AR・DR・KSR を空け、AR・DR の出発点を替えて 1 に戻る
5. AM・VIB が決まっていなければ、LFO を動かした voicefit.py sweep --lfo で振る

--rounds 回で合わなければ、check の点が最も小さかった回の値を残して、その点を "check" に書く。--fit-repeat は fit の --repeat。模型の描画には録音の雑音が無いので 1 で足りる。
--workers は、並べて回す音色の数（模型だけ。実チップは 1 つの台を順に使う）。
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "analysis", HERE.parent / "harness"):
    sys.path.insert(0, str(d))
import opllpatch as op  # noqa: E402
import regimage as ri  # noqa: E402
import voicefit as vf  # noqa: E402

LFO = ("M.AM", "M.PM", "C.AM", "C.PM")
# 良くなる欄が無いときに、初めに空いていた欄と一緒に空ける欄と、その出発点。速い・遅いの組み合わせを変えて、別の谷から始める
LOOSE = ("M.AR", "M.DR", "M.KR")
STARTS = ({"M.AR": 15, "M.DR": 4}, {"M.AR": 6, "M.DR": 8}, {"M.AR": 15, "M.DR": 12}, {"M.AR": 9, "M.DR": 2})


def say(k, text):
    print(f"{k:>2}: {text}", flush=True)


class Bench:
    """値のファイルと、道具の走らせ方"""

    def __init__(self, values, folder, port, device):
        self.path, self.folder, self.host = Path(values), Path(folder), ["--port", port, "--device", device]
        self.accept = vf.ACCEPT[vf.is_model(port)]
        self.lock = threading.Lock()

    def row(self, k):
        with self.lock:
            return json.loads(self.path.read_text(encoding="utf-8"))[str(k)]

    def update(self, k, change):
        with self.lock:
            values = json.loads(self.path.read_text(encoding="utf-8"))
            values[str(k)].update(change)
            ri.write(self.path, values)

    def apply(self, k, found):
        with self.lock:
            ri.apply(self.path, [found], lambda t: say(k, f"    {t}"))

    def listed(self, k):
        """{欄: 録音の読みで残った候補の並び}。値のファイルの並びは埋めると消えるので、始めの形を置いておき、続きから回すときはそれを読む"""
        kept = self.folder / f"listed{k}.json"
        found = {n: v for n, v in self.row(k).items() if n in op.FIELDS and isinstance(v, list)}
        if found or not kept.exists():
            kept.write_text(json.dumps(found), encoding="utf-8")
        return json.loads(kept.read_text(encoding="utf-8"))

    def run(self, name, k, tool, *more):
        """道具（"voicefit.py fit" の形）を 1 つ走らせる。結果の JSON のパス（道具が結果を出さなければ None）"""
        found, done = self.folder / f"{name}.json", self.folder / f"{name}.done"
        # fit の --out は、組ごとの録音の名前の頭
        out = str(self.folder / name) + ("" if tool.endswith(" fit") else ".wav")
        # 道具には、この音色だけの写しを渡す。元のファイルは、読んでいる間にほかの音色の列が書き換えることがある
        row, used = self.row(k), self.folder / f"values{k}.json"
        ri.write(used, {str(k): row})
        args = [*tool.split(), "--values", str(used), "--patch", str(k), *self.host, "--out", out, "--json", str(found), *more]
        mark = json.dumps([args, row])
        if found.exists() and done.exists() and done.read_text(encoding="utf-8") == mark:
            say(k, f"  {name}: done before")
            return found
        found.unlink(missing_ok=True)
        t = time.time()
        r = subprocess.run([sys.executable, str(HERE / args[0]), *args[1:]], env=dict(os.environ, PYTHONIOENCODING="utf-8"), capture_output=True, text=True, encoding="utf-8")
        (self.folder / f"{name}.log").write_text((r.stdout or "") + (r.stderr or ""), encoding="utf-8")
        say(k, f"  {time.strftime('%H:%M:%S')} {name}: exit {r.returncode}, {time.time() - t:.0f} s")
        if not found.exists():
            say(k, "    " + (r.stderr or r.stdout or "").strip()[-300:])
            return None
        done.write_text(mark, encoding="utf-8")
        return found


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path else None


def fill(bench, k, i, free, start, repeat):
    before = bench.row(k)
    start = {n: v for n, v in start.items() if n in free}
    found = bench.run(f"fit{k}_{i}", k, "voicefit.py fit", *(["--repeat", str(repeat)] if repeat else []),
                      *(["--start", ",".join(f"{n}={v}" for n, v in start.items())] if start else []))
    if not found:
        return
    r = read(found)
    if r.get("skipped"):
        say(k, f"    groups left out (too many voices): {r['skipped']}")
    bench.apply(k, found)
    if bench.row(k) == before:
        # 合う組が無かった。着いた値から、外れた欄を探す
        bench.update(k, {n: r["voice"][n] for n in free})


def settle(bench, k, rounds, repeat=None):
    """音色 k を合うまで回す。合えば True"""
    tries, start, opened, again = [], {}, set(LOOSE), False
    listed = bench.listed(k)
    for i in range(rounds):
        row = bench.row(k)
        free = [n for n in op.FIELDS if not isinstance(row[n], int) and n not in LFO]
        opened |= set(free)
        say(k, f"round {i}: open fields {free}")
        if free:
            fill(bench, k, i, free, start, repeat)
        found = bench.run(f"check{k}_{i}", k, "voicefit.py check", "--blocks", "2,4", "--hold", "1.0")
        if not found:
            return False
        seen = read(found)
        now = {n: bench.row(k)[n] for n in op.FIELDS}
        tries.append((seen["over"], now))
        say(k, f"    check {seen['over']:+.1f} dB{', matches' if seen.get('matches') else ''}")
        if seen.get("matches"):
            bench.apply(k, found)
            return True
        if i == rounds - 1:
            break
        wide = read(bench.run(f"wide{k}_{i}", k, "widescan.py"))
        better = sorted((point - wide["now"], n, u) for n, u, point in wide["moves"] if n is not None) if wide else []
        say(k, "    widescan " + " ".join(f"{n}={u}:{d:+.1f}" for d, n, u in better[:4]))
        # 写しの点の広がりの内の良さは、録音の揺れと区別できない
        better = [m for m in better if m[0] < min(seen["copies"]) - max(seen["copies"]) and m[0] <= better[0][0] + bench.accept]
        if better:
            _, n, u = next((m for m in better if m[2] in listed.get(m[1], ())), better[0])
            bench.update(k, {n: u})
        elif wide and wide["now"] <= bench.accept and not again:
            say(k, f"    the same values are {wide['now']:+.1f} dB in the widescan recording; taking the check again")
            again = True
        else:
            start = {n: v for n, v in now.items() if n in opened and isinstance(v, int)} | STARTS[i % len(STARTS)]
            bench.update(k, dict.fromkeys(opened))
    point, best = min(tries, key=lambda t: t[0])
    bench.update(k, dict(best, check=round(point, 1)))
    say(k, f"no match; keeping the closest round ({point:+.1f} dB)")
    return False


def lfo(bench, k):
    bits = [n for n in LFO if not isinstance(bench.row(k)[n], int)]
    if bits:
        found = bench.run(f"lfo{k}", k, "voicefit.py sweep", "--lfo", "--hold", "1.0", *[q for n in bits for q in ("--sweep", f"{n}=0-1")])
        if found:
            bench.apply(k, found)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="空いた欄を波形の比べで埋め、合うまで回す")
    ap.add_argument("values")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--patches", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--fit-repeat", type=int)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    if args.workers > 1 and not vf.is_model(args.port):
        ap.error("--workers is for the model only")
    bench = Bench(args.values, args.dir, args.port, args.device)
    bench.folder.mkdir(parents=True, exist_ok=True)
    matched = []

    def one(k):
        if settle(bench, k, args.rounds, args.fit_repeat):
            matched.append(k)
            lfo(bench, k)
        say(k, f"open fields {[n for n in op.FIELDS if not isinstance(bench.row(k)[n], int)]}")
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, [int(q) for q in args.patches.split(",")]))
    print(f"matched: {sorted(matched)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
