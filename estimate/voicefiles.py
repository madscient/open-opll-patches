"""音色表（data/*.json）から、エミュレータが読む音色ファイルを書き出す。

    py estimate/voicefiles.py DATA OUTDIR

DATA は ym2413b.json・ymf281.json・ym2423.json・vrc7.json・rhythm.json のあるフォルダ。OUTDIR に 2 つを書く。
- y8960_opll_voices.bin: blueMSX+ の Y8960（OPLLEX）用。576 バイト。YM2413・YM2423・YMF281・VRC7 の順の 4 バンクで、1 バンクは 18 音色
- mame-opll-instruments.zip: MAME 用。チップごとに 144 バイト（18 音色）のファイルが 1 つと、説明（README.txt）

18 音色は、1〜15 番、BD、HH/SD、TOM/CYM の順。1 音色はレジスタ 00h〜07h の 8 バイト。VRC7 にはリズムが無いので、ほかの 3 チップで測った組をそのまま入れる
（blueMSX+ の Y8960 は、バンクを VRC7 にしたままリズムを鳴らせる）。
同じ表からは、いつも同じバイト列の 2 つのファイルができる。
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

# (表のファイル名, MAME の機器の名前)。順は blueMSX+ のバンクの順
CHIPS = (("ym2413b", "ym2413"), ("ym2423", "ym2423"), ("ymf281", "ymf281"), ("vrc7", "ds1001"))
RHYTHM = ("BD", "HH/SD", "TOM/CYM")
SNARE_FROM_HH = 0x4F                 # 01h の VIB（b6）と MULT（b3-b0）
README = """OPLL instrument files for MAME
==============================

These are ESTIMATED values, not ROM dumps. They were estimated by comparing
recordings of real chips (DS1001/VRC7: renderings of an emulator, Nuked-OPLL).
https://github.com/madscient/open-opll-patches

How to use: extract this archive into MAME's "roms" folder, for example
roms/ym2413/ym2413_instruments.bin.

MAME expects the checksums of the ROM dumps, so it reports "WRONG CHECKSUMS"
for these files. It still runs.

License: MIT


MAME 用の OPLL の音色ファイル
=============================

ROM のダンプではなく、実チップの録音との比べから推定した値です
（DS1001/VRC7 は、エミュレータ Nuked-OPLL の描画から推定しました）。

使い方: この zip を、MAME の roms フォルダに展開してください
（例: roms/ym2413/ym2413_instruments.bin）。

MAME にはダンプのチェックサムが書かれているので、このファイルを使うと
「WRONG CHECKSUMS」という警告が出ますが、そのまま動きます。
"""


def octets(text):
    out = bytes.fromhex(text)
    if len(out) != 8:
        raise SystemExit(f"8 バイトでない: {text}")
    return out


def banks(data):
    """{表のファイル名: 18 音色 × 8 バイト}"""
    data = Path(data)
    sets = {s["name"]: octets(s["registers"]) for s in json.loads((data / "rhythm.json").read_text(encoding="utf-8"))["sets"]}
    drums = b"".join(sets[n] for n in RHYTHM)
    out = {}
    for chip, _ in CHIPS:
        patches = {p["number"]: p for p in json.loads((data / f"{chip}.json").read_text(encoding="utf-8"))["patches"]}
        if sorted(patches) != list(range(1, 16)) or any(p["undetermined"] for p in patches.values()):
            raise SystemExit(f"{chip}.json: 1〜15 番がそろっていないか、決まっていない欄がある")
        out[chip] = b"".join(octets(patches[k]["registers"]) for k in range(1, 16)) + drums
    return out


def bluemsx(bank):
    """blueMSX+ のコアは、スネアの音程を SD の演算子の位相から作る。Nuked-OPLL は HH の位相から作るので、HH の VIB と MULT を SD の欄に写して揃える"""
    b = bytearray(bank)
    hh, sd = 16 * 8, 16 * 8 + 1
    b[sd] = b[sd] & ~SNARE_FROM_HH | b[hh] & SNARE_FROM_HH
    return bytes(b)


def write(data, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    every = banks(data)
    voices, archive = outdir / "y8960_opll_voices.bin", outdir / "mame-opll-instruments.zip"
    voices.write_bytes(b"".join(bluemsx(every[chip]) for chip, _ in CHIPS))
    with zipfile.ZipFile(archive, "w") as z:
        files = [("README.txt", README.replace("\n", "\r\n").encode("utf-8"))]
        files += [(f"{device}/{device}_instruments.bin", every[chip]) for chip, device in CHIPS]
        for name, body in files:
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))      # 時刻と作った OS を固定し、同じ表から同じバイト列にする
            info.create_system = 0
            z.writestr(info, body)
    return voices, archive


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="音色表から、エミュレータが読む音色ファイルを書き出す")
    ap.add_argument("data")
    ap.add_argument("outdir")
    args = ap.parse_args(argv)
    for path in write(args.data, args.outdir):
        print(f"{path}: {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
