"""台のスロットに載っているチップが何かを、内蔵音色の 1 つで確かめる。

    py estimate/chipid.py --port P --device N --out REC.wav [--patch 8] [--blocks 4] [--repeat 6] [--reuse-only]

estimate/values の YM2413B・YM2423・YMF281 の値で音色 --patch のユーザー音色を 3 つ作り、内蔵音色と混ぜて鳴らして波形を比べる（voicefit の measure）。
合ったものがそのチップ。--port に書いたチップの名前は、この結果とは別物（プラグインはモジュールに載っているチップを読めない）。
既定の 8 は、3 つのチップでキャリアの倍率が 1・4・2 と違い、どれも 8 バイトが決まっている。
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import modfit as mf  # noqa: E402
import voicefit as vf  # noqa: E402

CHIPS = ("ym2413b", "ym2423", "ymf281")
# 違うチップの値は 20dB 以上外れる。voicefit の合否の線（1.5dB）は 1 段違いの音色を見分けるためのもので、ここでは要らない
MARGIN = 10.0


def main(argv=None):
    ap = argparse.ArgumentParser(description="台のスロットに載っているチップを内蔵音色で確かめる")
    ap.add_argument("--port", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--blocks", default="4")
    ap.add_argument("--repeat", type=int, default=6)
    ap.add_argument("--rom-repeat", type=int, default=8)
    ap.add_argument("--reuse-only", action="store_true", help="録ってある録音を読み直すだけ")
    args = ap.parse_args(argv)
    mf.REUSE_ONLY = args.reuse_only
    voices = [vf.base_voice(json.loads((HERE / "values" / f"{c}.json").read_text(encoding="utf-8")), args.patch) for c in CHIPS]
    print(f"patch {args.patch}; {args.port}", flush=True)
    mean, line, _ = vf.measure(args.patch, voices, args.port, args.device, args.out, [int(b) for b in args.blocks.split(",")], args.repeat,
                               args.rom_repeat, lambda t: print(t, flush=True))
    if mean is None:
        return 1
    for v, c in enumerate(CHIPS):
        print(f"    {c:8s} {line(v)}")
    first, second = sorted(range(len(CHIPS)), key=lambda v: mean[v])[:2]
    told = mean[second] - mean[first] > MARGIN and mean[first] < MARGIN
    print(f"    this is {CHIPS[first]}" if told else "    cannot tell")
    return 0 if told else 1


if __name__ == "__main__":
    sys.exit(main())
