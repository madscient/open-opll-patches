"""鳴らし通した音には出ない DR・SL を、音の途中で音色を替えて読む。SL 0 の裏に隠れた DR、DR 0 の裏に隠れた SL、DR 0 と SL 0 の区別。

    py estimate/hiddeneg.py all --port P --device N --out DIR --json OUT [--patches 1,...,15] [--reuse-only]
    py estimate/hiddeneg.py rom [--values V.json] --port P --device N --out REC.wav --json OUT [--patches 1,...,15] [--seed 1] [--block 4] [--reuse-only]
    py estimate/hiddeneg.py join --values V.json --takes A.json,B.json,...
    py estimate/hiddeneg.py fast --patches 14M,5C,... --port P --device N --out REC.wav [--seed 1] [--reuse-only] [--json OUT]
    py estimate/hiddeneg.py fast --truths 10 --port MODEL:OPLL --out REC.wav [--seed 1]
    py estimate/hiddeneg.py edge --patches 1M,15M,... --port P --device N --out REC.wav [--truths 8] [--seed 1] [--reuse-only] [--json OUT]
    py estimate/hiddeneg.py attack --patches 5M,8M,... --values V.json --port P --device N --out REC.wav [--truths 8] [--seed 1] [--lengths 0,1] [--repeat 2] [--from-ar 3] [--reuse-only] [--json OUT]
    py estimate/hiddeneg.py sl --patches 9M,... --port P --device N --out REC.wav [--seed 1] [--block 4] [--reuse-only] [--json OUT]
    py estimate/hiddeneg.py deep --patches 13C,11M,... --values V.json --port P --device N --out REC.wav [--truths 6] [--seed 1] [--block 4] [--depths 40,44.5,0.5] [--repeat 4] [--reuse-only] [--json OUT]
    py estimate/hiddeneg.py hold --patches 6M,... --port P --device N --out REC.wav [--values V.json] [--truths 8] [--seed 1] [--block 4] [--reuse-only] [--json OUT]
    py estimate/hiddeneg.py truth --port P --device N --out REC.wav [--truths 10] [--seed 1] [--block 4] [--reuse-only] [--json OUT]

エンベロープは、音色を替えても段と深さが続き、速さと SL だけが新しい音色のものになる。減衰の段が持続の段に移るのは、深さの上位 4 ビット（3dB ごと）が SL と等しい間だけなので、
SL より深い所から始めた減衰の段は、SL で止まらずに内蔵音色の DR で下がり続ける。

1 つの音は、下ごしらえ（ユーザー音色）→ 的（内蔵音色。30h の 1 回の書き込みで替わる）→ 読み取り（ユーザー音色）の順に替える。
- 下ごしらえ: AR 15・SL 15・EGT 1。DR 0 なら 0dB の減衰の段のまま、DR 6 で 0.12 秒なら約 13dB（ブロック 4。2 では 11dB、6 では 16dB）の減衰の段に置く
- 読み取り: DR 0・SL 15・EGT 1。段と深さをそのまま止める。キャリアは MULT 1、モジュレータは MULT 4・TL 20・FB 0 なので、キャリアの線（1 倍）とその横の線（3・5 倍）の比から
  モジュレータの深さ、横の線に取られた分を戻した大きさからキャリアの深さが、的の音色の形によらずに読める。モジュレータの深さが読めるのは約 8〜26dB の間
  （それより浅いと比が 1 つの深さに決まらず、深いと演算子の出力の最後の 1 段が残って止まって見える）。その後、モジュレータ、キャリアの順に DR を 9 にする。
  減衰の段なら SL 15 まで落ち、持続の段なら止まったまま（EGT 1）

音の種類（的の長さは DEPTHS）:
- key: 下ごしらえをせず、的をキーオンして止まるまで押してから読む。ふつうに鳴らした音がどちらの段にいるか
- top: 0dB の減衰の段から 20ms だけ的にする。SL 0 なら持続の段に移り、SL 1 以上なら（20ms で SL に着く速い DR を除いて）減衰の段のまま
- C・M: キャリアかモジュレータの片方を減衰の段に下げてから、的の長さを振る（C ではモジュレータを SL 15 まで落として黙らせる）。下ごしらえより浅い SL の音色は DR で下がり続け、
  深い SL の音色は SL で止まる
- ref: 的を挟まない（下ごしらえ → 読み取り）。深さの基準

all は、下の読みを続けて回し、演算子ごとの答えを 1 つの JSON にまとめる（assemble.py が読む）。値のファイルは要らない。録音は DIR に置く。順と、どの演算子に何を回すか:
1. rom をブロック 2・4・6 で録り、join と同じ判定で、どの回とも合う (DR, KSR, SL, 持続の段の速さ) を出す
2. DR が 1 つに決まらず全部 8 以上なら fast。その候補に 12 以上が残れば edge
3. DR が 0 だけで SL が決まらなければ sl。どの深さでも止まらなければ、続けて deep。DR が 0 でなければ、SL が決まらず全部 6 以上のときと、DR が 1 つに決まっていて SL の候補に 6 以上が
   混じるとき（rom は浅い SL と深い SL を分けられず、「1 か 2 か 7 以上」のように出すことがある）に deep。持続の段の速さが決まらなければ hold
4. attack は全部の演算子

rom は 1 回の録音を読む。--values が無ければ、AR が分からないので key の音を 3 秒押す。join は、ブロックや順の違う回をまとめ、どの回とも合う (DR, KSR)・SL・持続の段の速さを出す。値のファイルの値が入っているかを並べるので、別の読み方で決めた値との突き合わせになる。
fast は、rom で「速い」としか出ない DR のためのもので、的の間だけブロックを 1 か 4 に替え、数 ms ずつ振る。
edge は、fast でも底まで落ちてしまう DR 12 以上のためのもの。的の長さを 1ms 前後にし、同じ録音の中の、DR のレジスタ 1 つだけを書き替えて作った DR 12〜15 と比べる（どちらも書き込み 1 回どうしの間なので、
書き込みにかかる時間が打ち消し合う）。--truths を付けると、同じ作り方の DR 11〜15・KSR 0・1 を、物差しと別に混ぜて採点する。sl は、DR 0 の演算子の SL を、替えるときの深さを振って読む（同じ段のときだけ持続の段に移る）。
どの深さでも移らなければ、替えた深さの無い SL を候補に残す。DR が 0 でない演算子には使わない（的の間に下がって隣の段に入り、モジュレータでは外れることがある）。
attack は AR を読む。攻撃の段も音色を替えて続き、AR 0 のユーザー音色に替えるとそこで止まる。読む側だけを AR 0 でキーオンして 48dB の底に止め、的の長さだけ内蔵音色で上がらせ、また止めて深さを読む。
相手の演算子の速さに隠れないので、キャリアより早く立ち上がるモジュレータの AR も読める。答えは、AR・DR のレジスタ 1 つだけを書き替えて作った AR 3〜15・KSR 0・1 のうち、上がり方の最も近いもの。
実チップで分かれにくい AR 12〜14 は、--lengths 0,1 --repeat 20 --from-ar 11 のように、いちばん短い長さ（ミリ秒）だけを、速い物差しだけと、何度も並べて比べる。
hold は、持続の段の速さ（EGT 0 なら RR、EGT 1 なら 0）を読む。SL 4 で持続の段に止めておいた音から的に替えると、的の SL に関わらず、的の持続の段の速さで下がる。
SL が深くて、ふつうに鳴らした音では持続の段に届かない音色の RR が読める。
deep は、SL 6 以上の SL を読む。替えるときの深さを 18〜44dB に振り、替えた後に持続の段に移ったかを見る。深い所では DR 9 にしても落ちる余地が無いので、印を逆にする
（読み取りは DR 0 なので減衰の段は止まったまま、EGT を 0 にすると持続の段だけが RR 9 で落ちる）。モジュレータは TL 0 で読む。
どの深さでも移らなければ SL 15 か、替える前に通り過ぎている SL 5 以下。この 2 つは deep では分かれない（rom か sl で分ける）。
truth と fast --truths は答えをユーザー音色で作る（8 個の書き込みで替わるので、実チップでは数 ms かかる。fast の長さではそれが効くので、fast --truths は模型だけで使う）。
"""
import argparse
import functools
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
import hwcheck  # noqa: E402
import modfit as mf  # noqa: E402
import opllpatch as op  # noqa: E402
import pairdiff as pd  # noqa: E402
import slcheck as sc  # noqa: E402

FNUM = mf.FNUM
READER = dict({n: 0 for n in op.FIELDS}, **{"C.ML": 1, "M.ML": 4, "M.TL": 20, "C.AR": 15, "M.AR": 15, "C.SL": 15, "M.SL": 15, "C.RR": 15, "M.RR": 15, "C.EG": 1, "M.EG": 1})
DEAD = dict(READER, **{"C.EG": 0, "M.EG": 0, "C.DR": 15, "M.DR": 15})
PRIMER_DR, PRIME = 6, 0.12                    # ブロック 4 で約 13dB（SL の段で 4）
DEPTHS = [0.02, 0.06, 0.2, 0.6]               # 的にしておく長さ（秒）
READ, FALL = 0.09, 0.11                       # 読み取りを止めておく長さ、DR 9 にしてから読むまでを含む長さ（秒）
WINDOW = 0.06                                 # 線を読む窓（秒）
DROPPED = 3.0                                 # DR 9 にした後、これより下がれば減衰の段（dB）
LOUD = 30.0                                   # キャリアが 0dB からこれより下がった音では、横の線が雑音に埋もれるので、モジュレータを読まない（dB）
MARKED = {"C": 40.0, "M": 26.0}               # 段が読めるのはこの深さまで。先は、落ちても線が雑音か演算子の出力の最後の 1 段に埋もれ、下がる余地が無い（dB）
TOL_DB, TOL_RATE, TOL_S = 1.0, 0.08, 0.002    # 下がり方の許す差（dB と、下がる量に対する割合）と、書き込みの時刻の許す差（秒）
CAP = {"C": 25.0, "M": 14.0}                  # 下ごしらえの深さからこれより下がった点は「これ以上」としてだけ使う（dB）
EG_UNIT = 0.2911                              # dB/秒
FAST = [0.0025, 0.004, 0.006, 0.009, 0.013, 0.02, 0.03]      # fast で的にしておく長さ（秒）
FAST_PRIME = {"C": (0.04, 0.12), "M": (0.075, 0.12)}          # fast の下ごしらえ（ブロック 4）。約 4.5dB か 8.4dB と、13.4dB。SL の段と重なった方は動かないので 2 通り
FAST_BLOCKS = (1, 4)                          # 的の間のブロック。KSR の 2 通りは、1 つのブロックでは隣の DR と見分けにくい
FAST_LAG = np.linspace(-0.6e-3, 0.6e-3, 7)    # 的の長さの、全部の音に共通の決まったずれ（秒）
EDGE = [0.0, 0.0003, 0.0006, 0.001, 0.0015]   # edge で的にしておく長さ（秒）
EDGE_KEYS = ((0, 0), (3, 1))                  # edge の的の間の (ブロック, F-Num の上位)。前は KSR によらず 4 × DR ちょうど、後ろは KSR 1 だけが約 3 倍速い
EDGE_USE = {"C": (2.0, 30.0), "M": (2.0, 10.0)}     # 速さを出すのに使う、下がった量の幅（dB）
ATTACK = [0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256]    # attack で的にしておく長さ（秒）。AR が 1 つ違うと 2 倍なので、2 倍ずつで足りる
ATTACK_SHORT = [0.0, 0.0003, 0.0006]          # 書き込みを詰められる模型でだけ足す長さ。AR 12〜14 を分ける。実チップの台では 0.7ms より縮まない
ATTACK_TL = 32                                # attack でモジュレータを読む TL。0dB でも変調が折り返さず、約 18dB の深さまで読める
ATTACK_DEEP = {"C": 36.0, "M": 18.0}          # これより深い点は「これ以上」としてだけ使う（dB）
HOLD_SL = 4                                   # hold で、読む演算子を持続の段に止めておく SL（12dB）
HOLD_LENGTHS = [0.008, 0.02, 0.06, 0.2, 0.6]  # hold で的にしておく長さ（秒）
DEEP = dict(READER, **{"M.TL": 0, "C.RR": 9, "M.RR": 9})      # deep の読み取り
DEEP_FROM, DEEP_TO, DEEP_STEP = 18.0, 44.5, 1.0      # deep で替えるときの深さ（dB）。45dB から先は、下ごしらえの音色が自分の SL 15 で持続の段に移る
DEEP_EDGE = 0.8                               # deep で、段の境目からこれより近い深さの音は数えない（dB）
LEFT = 0.8                                    # いちばん浅い点からこれより深い点は、上がりきった後に下がったか、上がりきらずに止まったと数える（dB）
SLOW = {3: 2.2, 4: 1.6, 5: 0.9, 6: 0.7}       # AR ごとの、key の音を押す長さ（秒）。ほかは 0.5
TO_TARGET, TO_READER = (2, 3, 6, 7, 4, 5, 0, 1), (0, 1, 4, 5, 6, 7, 2, 3)     # 答えの分かる音色に替えるときの書き込みの順


def build(targets, notes, block, seed):
    """targets {名前: 内蔵音色の番号か、ユーザー音色の dict}、notes [(名前, 種類, 下ごしらえの (C.DR, M.DR) か None, 下ごしらえの長さ, 的の長さ)]。
    (曲, 音ごとの {書き込みの番号…}, 目印のキーオン)。番号は、実際に書いた時刻の記録と突き合わせるため"""
    lo, hi = FNUM & 0xFF, FNUM >> 8
    key = (block << 1) | hi
    rng = np.random.default_rng(seed)
    ev, plan, marks, t = [(0.0, 0x0F, 0x02), (0.0, 0x0E, 0x00), (0.0, 0x10, lo)], [], [], mf.HW_LEAD
    mark, reader, dead = op.encode(pd.MARK), op.encode(READER), op.encode(DEAD)

    def put(at, *writes):
        first = len(ev)
        ev.extend((at, r, v) for r, v in writes)
        return first, len(ev) - 1

    for _ in range(pd.MARKS):
        put(t, *enumerate(mark), (0x20, (7 << 1) | hi), (0x30, 0x00))
        marks.append(ev[put(t + pd.KEY, (0x20, 0x10 | (7 << 1) | hi))[0]][0])
        put(t + pd.KEY + 0.03, (0x20, (7 << 1) | hi))
        t += 0.15
    t += 0.1
    for i in rng.permutation(len(notes)):
        name, kind, drs, prime, length = notes[i]
        target = targets.get(name)
        user = isinstance(target, dict)
        regs = op.encode(target) if user else None
        row = {"name": name, "kind": kind, "length": length, "prime": prime}
        if kind.startswith("attack"):
            part, low, ar, kr = kind.split()[1:]
            reg, flags = (4, 0) if part == "M" else (5, 1)
            # AR 15 は、キーオンの時にだけ一気に 0dB へ上がり、攻撃の途中で替えても動かない。0dB の基準（name が ref）は初めから AR 15 で鳴らす
            held = op.encode(dict(READER, **{"M.TL": ATTACK_TL, part + ".AR": 15 if name == "ref" else 0}, **({"M.DR": 15} if part == "C" else {})))
            put(t, *enumerate(held), (0x20, key), (0x30, 0x00))
            row["on"] = put(t + 0.02, (0x20, 0x10 | key))[0]
            begin = t + 0.02 + prime
            put(begin, (flags, held[flags] | int(kr) << 4), (0x20, 0x10 | int(low)))
            begin += 0.012
            row["into"] = put(begin, (reg, int(ar) << 4) if target is None else (0x30, target << 4))
            row["back"] = put(begin + length, (reg, held[reg]) if target is None else (0x30, 0x00))
            put(begin + length + 0.004, (0x20, 0x10 | key), (flags, held[flags]))
            end = begin + length + 0.004 + READ
            row["m"] = row["c"] = row["end"] = put(end, *[(r, dead[r]) for r in (0, 1, 4, 5, 6, 7)])[0]
            put(end + 0.03, (0x20, key))
            plan.append(row)
            t = end + 0.05 + float(rng.random()) * 0.02
            continue
        hold, deep = kind.startswith("hold"), kind.startswith("deep")
        if deep:
            regs_at = op.encode(DEEP)
            put(t, *enumerate(op.encode(dict(DEEP, **{"C.DR": drs[0], "M.DR": drs[1]}))), (0x20, key), (0x30, 0x00))
            row["on"] = put(t + 0.02, (0x20, 0x10 | key))[0]
            begin = t + 0.02 + prime
            if length:
                row["into"] = put(begin, *([(r, regs[r]) for r in TO_TARGET] if user else [(0x30, target << 4)]))
            out = begin + length
            if user or not length:
                row["back"] = put(out, *[(r, regs_at[r]) for r in TO_READER])
            else:
                put(begin + 0.004, *enumerate(regs_at))
                row["back"] = put(out, (0x30, 0x00))
            row["m"] = put(out + READ, (0, regs_at[0] & 0xDF))[1]
            row["c"] = put(out + READ + FALL, (1, regs_at[1] & 0xDF))[1]
            end = out + READ + 2 * FALL
            row["end"] = put(end, *[(r, dead[r]) for r in (0, 1, 4, 5, 6, 7)])[0]
            put(end + 0.03, (0x20, key))
            plan.append(row)
            t = end + 0.05 + float(rng.random()) * 0.02
            continue
        if hold:
            put(t, *enumerate(op.encode(holding(kind))), (0x20, key), (0x30, 0x00))
            row["on"] = put(t + 0.02, (0x20, 0x10 | key))[0]
            begin = t + 0.02 + prime
        elif drs is None:
            put(t, *(enumerate(regs) if user else [(0x30, target << 4)]), (0x20, key))
            row["on"] = put(t + 0.02, (0x20, 0x10 | key))[0]
            begin = t + 0.02
        else:
            put(t, *enumerate(op.encode(dict(READER, **{"C.DR": drs[0], "M.DR": drs[1]}))), (0x20, key), (0x30, 0x00))
            row["on"] = put(t + 0.02, (0x20, 0x10 | key))[0]
            begin = t + 0.02 + prime
        if kind.startswith("edge"):
            part, low, dr, kr = kind.split()[1:]
            reg, flags = (4, 0) if part == "M" else (5, 1)
            # 的の前後は、書き込み 1 回ずつだけにする。ブロックと KSR は、DR 0 で動かない間に替えておく
            row["stop"] = put(begin, (0x04, reader[4]), (0x05, reader[5]), (flags, reader[flags] | int(kr) << 4), (0x20, 0x10 | int(low)))[1] - 2
            begin += 0.012
            row["into"] = put(begin, (reg, 0xF0 | int(dr)) if target is None else (0x30, target << 4))
            row["back"] = put(begin + length, (reg, reader[reg]) if target is None else (0x30, 0x00))
            out = begin + length + 0.004
            put(out, (0x20, 0x10 | key), (flags, reader[flags]))
        elif kind.startswith("fast"):
            low = (int(kind.split()[2]) << 1) | hi
            row["stop"] = put(begin, (0x04, reader[4]), (0x05, reader[5]))[1]
            begin += 0.012
            row["into"] = (put(begin, (0x20, 0x10 | low), *([(r, regs[r]) for r in TO_TARGET] if user else [(0x30, target << 4)]))[1],) * 2
            out = begin + length
            row["back"] = put(out, *([(r, reader[r]) for r in TO_READER] if user else [(0x30, 0x00)]), (0x20, 0x10 | key))
        else:
            if (hold or drs is not None) and length:
                row["into"] = put(begin, *([(r, regs[r]) for r in TO_TARGET] if user else [(0x30, target << 4)]))
            out = begin + length
            if user or not length:
                row["back"] = put(out, *[(r, reader[r]) for r in (TO_READER if user or hold else (4, 5))])
            else:
                put(begin + 0.004, *([(r, reader[r]) for r in ((4, 5) if drs else range(8))]))
                row["back"] = put(out, (0x30, 0x00))
        row["m"] = put(out + READ, (0x04, 0xF9))[1]
        row["c"] = put(out + READ + FALL, (0x05, 0xF9))[1]
        end = out + READ + 2 * FALL
        row["end"] = put(end, *[(r, dead[r]) for r in (0, 1, 4, 5, 6, 7)])[0]
        put(end + 0.03, (0x20, key))
        plan.append(row)
        t = end + 0.05 + float(rng.random()) * 0.02
    put(t, (0x0F, 0x00))
    at = [e[0] for e in ev]
    order = np.argsort(at, kind="stable")
    where = np.empty(len(at), dtype=int)
    where[order] = np.arange(len(at))
    return mf.write_events([(round(a * mf.R), r, v) for a, r, v in ev], t + 0.1), plan, marks, np.array(at), where


def holding(kind):
    """hold の下ごしらえの音色。読む演算子を SL 4 の持続の段に止める。C ではモジュレータを黙らせ、M ではキャリアを 0dB の持続の段（s）か減衰の段（d）に置く"""
    part, *carrier = kind.split()[1:]
    held = dict(READER, **{part + ".DR": 15, part + ".SL": HOLD_SL})
    return dict(held, **({"M.DR": 15} if part == "C" else {"C.SL": 0} if carrier == ["s"] else {}))


def sent(wav, at, where):
    """書き込みごとの、実際に呼んだ時刻（曲の頭からの秒）。記録には 1ms を超えて遅れた書き込みだけが [予定の秒, 遅れの ms] で書いた順に並ぶ。
    同じ時刻の書き込みは後ろほど遅れるので、後ろから割り当てる。模型の描画には記録が無い"""
    path = Path(wav).with_suffix(".late.json")
    if not path.exists():
        return at
    late = defaultdict(list)
    for t, ms in json.loads(path.read_text(encoding="utf-8")):
        late[round(t * mf.R)].append(ms / 1000)
    same = defaultdict(list)
    for i in np.argsort(where):
        same[round(at[i] * mf.R)].append(i)
    out = np.array(at)
    for t, ds in late.items():
        if len(ds) > len(same[t]):
            raise SystemExit(f"{path}: {len(ds)} late writes at {t / mf.R:.3f} s, but the song has {len(same[t])}")
        for i, d in zip(same[t][-len(ds):], ds):
            out[i] += d
    return out


def ratio_table():
    """横の線とキャリアの線の比から (変調の指数, キャリアの線に残る割合)。横の線は J1、キャリアは J0"""
    i = np.linspace(0, 1.9, 1901)
    a = np.linspace(0, np.pi, 2001)
    j0 = np.cos(i[:, None] * np.sin(a)).mean(axis=1)
    j1 = np.cos(a - i[:, None] * np.sin(a)).mean(axis=1)
    return i, j0, j1 / j0


INDEX, J0, RATIO = ratio_table()


def lines(x, rate, t, f0):
    """時刻 t から WINDOW 秒の (キャリアの大きさ dB, 変調の指数 dB)"""
    a = int(t * rate)
    n = int(WINDOW * rate)
    seg = x[a:a + n] * np.hanning(n)
    e = np.exp(-2j * np.pi * f0 * np.arange(n) / rate)
    amp = [abs(np.sum(seg * e ** k)) * 4 / n for k in (1, 3, 5)]
    r = np.sqrt((amp[1] ** 2 + amp[2] ** 2) / 2) / (amp[0] + 1e-12)
    i = float(np.interp(r, RATIO, INDEX))
    return 20 * np.log10(amp[0] / float(np.interp(i, INDEX, J0)) + 1e-9), 20 * np.log10(i + 1e-6)


def read_notes(x, rate, plan, marks, at, where, wav, block):
    """音ごとに、深さ（C・M。大きいほど上。基準は決めていない）と、DR 9 にした後に下がった量"""
    off = sc.offset_of(x, rate, marks)
    when = sent(wav, at, where) + off
    f0 = FNUM * hwcheck.CLOCK / 72 / 2 ** (19 - block)
    out = []
    for p in plan:
        back, m, c, end = when[p["back"][1]], when[p["m"]], when[p["c"]], when[p["end"]]
        held = lines(x, rate, m - WINDOW - 0.002, f0)
        after_m = lines(x, rate, c - WINDOW - 0.002, f0)
        after_c = lines(x, rate, end - WINDOW - 0.002, f0)
        into = when[p["into"][0]] if "into" in p else None
        # 0dB の近くのモジュレータは変調が深く、比が折り返して別の深さに見える。動いたかどうかは、キャリアの線の動きにも出る
        moved = max(held[1] - after_m[1], abs(held[0] - after_m[0])) if p["kind"] in ("key", "top") else held[1] - after_m[1]
        out.append(dict(p, C=held[0], M=held[1], C_fall=after_m[0] - after_c[0], M_fall=moved,
                        real=(when[p["back"][0]] - into) if into is not None else p["length"], primed=(when[p["stop"]] if "stop" in p else into or back) - when[p["on"]]))
    return out, off


def rom_notes(attack, seconds=DEPTHS):
    """attack は {名前: 遅い方の AR}。1 回分の音の一覧"""
    notes = [("ref", k, d, t, 0) for k, d, t in (("ref top", (0, 0), 0.03), ("ref C", (PRIMER_DR, 15), PRIME), ("ref M", (0, PRIMER_DR), PRIME)) for _ in range(3)]
    for n, ar in attack.items():
        notes += [(n, "key", None, 0, SLOW.get(ar, 0.5 if ar > 2 else 3.0)), (n, "top", (0, 0), 0.03, 0.02)]
        notes += [(n, "C", (PRIMER_DR, 15), PRIME, s) for s in seconds] + [(n, "M", (0, PRIMER_DR), PRIME, s) for s in seconds]
    return notes


def record(targets, notes, args):
    if args.port.upper().startswith("MODEL") and not args.port.upper().endswith("VRC7") and any(not isinstance(v, dict) for v in targets.values()):
        # 模型の内蔵音色は、模型が持っている既存の表。VRC7 だけは、その模型が測る対象
        raise SystemExit(f"{args.port}: reading the built-in voices of a model is reading the table it carries")
    song, plan, marks, at, where = build(targets, notes, args.block, args.seed)
    print(f"{args.port}; {len(plan)} notes, {song.time / mf.R:.0f} s", flush=True)
    mf.record_if_needed(song, Path(args.out), args.port, args.device)
    rate, x = hwcheck.read_wav(args.out)
    return read_notes(np.asarray(x, dtype=np.float64), rate, plan, marks, at, where, args.out, args.block)


def collect(notes, block):
    """{(名前, 部分, 種類): [(的にした実際の秒, 下がった量 dB, 読み取りを DR 9 にした後に下がった量 dB)]}。種類は key・top・fall。
    fall の下がった量は同じ下ごしらえの ref から、key と top は 0dB から（浅いモジュレータは折り返すので、深さとしては使えない）"""
    primer = slopes(block)[PRIMER_DR, 0]
    # 下ごしらえの長さが書き込みの遅れで変わった分を、下ごしらえの速さで戻す
    level = lambda n, part: n[part] + (primer * (n["primed"] - PRIME) if n["kind"] in (part, "ref " + part) else 0.0)
    base = {(k, part): float(np.mean([level(n, part) for n in notes if n["kind"] == "ref " + k])) for k, part in (("C", "C"), ("M", "M"), ("top", "C"), ("top", "M"))}
    out = defaultdict(list)
    for n in notes:
        if n["name"] == "ref":
            continue
        for part in "CM":
            if part == "M" and base["top", "C"] - n["C"] > LOUD:
                continue
            if n["kind"] == part:
                out[n["name"], part, "fall"].append((n["real"], base[part, part] - level(n, part), n[part + "_fall"], n["primed"]))
            elif n["kind"] in ("key", "top"):
                zero = base["top", "C"] if part == "C" else base["M", "M"] + primer * PRIME
                out[n["name"], part, n["kind"]].append((n["real"], zero - n[part], n[part + "_fall"], n["primed"]))
    return out, base


def mark(part, depth, left):
    """深さ depth（dB）で DR 9 にしたら left だけ下がった点の段。読めない深さなら None"""
    return None if depth > MARKED[part] else "decay" if left > DROPPED else "sustain"


def stage(rows, part):
    """0dB から測った音（key・top）の段。割れたか、深くて読めなければ None。モジュレータの深さは折り返しているかもしれないので、動いたものは深さによらず減衰にする"""
    seen = {mark(part, 0.0 if part == "M" and r[2] > DROPPED else r[1], r[2]) for r in rows}
    return seen.pop() if len(seen) == 1 else None


@functools.lru_cache
def slopes(block):
    """{(DR, KSR): dB/秒}。速さは 4 × DR + 音程の分で、4 で 2 倍になる（EG_UNIT は模型の傾きから。modfit.rate_table の DR 1〜8 と 1.5% の内で同じ）"""
    code = (block << 1) | (FNUM >> 8)
    return {(dr, kr): speed(4 * dr + (code if kr else code >> 2)) if dr else 0.0 for dr in range(16) for kr in (0, 1)}


def speed(r):
    """速さの番号から dB/秒。60 から先は同じ"""
    r = min(60, r)
    return EG_UNIT * (4 + r % 4) * 2 ** (r // 4)


def fit(rows, table, cap):
    """下がり方の合う (DR, KSR)。cap より深い点は「cap 以上」としてだけ使う"""
    def near(v, sec, fall):
        low, high = (min(max(0.0, v * (sec + d)), cap) for d in (-TOL_S, TOL_S))
        return low * (1 - TOL_RATE) - TOL_DB <= min(fall, cap) <= high * (1 + TOL_RATE) + TOL_DB

    return [k for k, v in sorted(table.items()) if all(near(v, sec, fall) for sec, fall, _, _ in rows)]


def report(found, names, table, known=None, log=print):
    """名前ごと・部分ごとに 1 行。known {名前: 値のファイルの音色} があれば、その DR・KSR・SL を並べる"""
    out = {}
    for n in names:
        for part in "CM":
            key, top, fall = (found.get((n, part, k), []) for k in ("key", "top", "fall"))
            ok = fit(fall, table, CAP[part]) if fall else []
            text = " ".join(f"{sec * 1000:4.0f}ms {f:5.1f}" for sec, f, _, _ in sorted(fall))
            v = known[n] if known else None
            say = f" | values DR {v[part + '.DR']} KSR {v[part + '.KR']} SL {v[part + '.SL']}" if v else ""
            log(f"  {n}{part}: key {stage(key, part) or 'unread':7s} ({', '.join(f'{r[1]:.1f}' for r in key)} dB) top {stage(top, part) or 'unread':7s}| {text} | (DR, KSR) {ok}{say}")
            out[f"{n}{part}"] = {"key": stage(key, part), "top": stage(top, part), "fall": fall, "ok": ok}
    return out


def truth_voice(rng):
    """エンベロープの隠れる形を混ぜた乱数のユーザー音色"""
    v = dict({n: 0 for n in op.FIELDS}, **{"C.ML": 1, "M.ML": int(rng.integers(1, 4)), "M.TL": int(rng.integers(20, 50)), "M.FB": int(rng.integers(0, 6))})
    for part in "CM":
        shape = rng.integers(3)
        v.update({part + ".AR": int(rng.integers(8, 16)), part + ".DR": 0 if shape == 0 else int(rng.integers(1, 10)), part + ".SL": 0 if shape == 1 else int(rng.integers(1, 3)),
                  part + ".EG": 1, part + ".RR": int(rng.integers(1, 9)), part + ".KR": int(rng.integers(2))})
    return v


def slower_attack(voice):
    """2 つの演算子の遅い方の AR。決まっていなければ 0（いちばん長く押す）"""
    ars = [voice["C.AR"], voice["M.AR"]] if voice else [None]
    return min(ars) if all(isinstance(a, int) for a in ars) else 0


def read_all(args):
    """rom から attack までを続けて回し、演算子ごとの候補を 1 つの JSON にまとめる。--patches は 3（両方の演算子）か 11C の形"""
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    ops = [o for q in args.patches.split(",") for o in ([q] if q[-1] in "CM" else [q + "C", q + "M"])]

    def take(name, cmd, names, *more):
        if not names:
            return {}
        out = folder / f"{name}.json"
        print(f"[{cmd}] {','.join(names)}", flush=True)
        main([cmd, "--patches", ",".join(names), "--port", args.port, "--device", args.device, "--out", str(folder / f"{name}.wav"), "--json", str(out), *more,
              *(["--reuse-only"] if args.reuse_only else [])])
        found = json.loads(out.read_text(encoding="utf-8"))
        return found if cmd == "rom" else found.get("ops", found)

    patches = sorted({o[:-1] for o in ops}, key=int)
    takes = [take(f"h{b}", "rom", patches, "--block", str(b)) for b in mf.EG_BLOCKS]
    rom = {o: [c for c in itertools.product(range(16), (0, 1), range(16), range(16)) if agree([(t["block"], t["ops"][o]) for t in takes], o[-1], *c)] for o in ops}
    dr, sl, rate = ({o: {c[i] for c in v} for o, v in rom.items()} for i in (0, 2, 3))
    quick = [o for o in ops if len(dr[o]) > 1 and min(dr[o]) >= 8]
    fast = take("hf", "fast", quick)
    edge = take("hq", "edge", [o for o in quick if max(c[0] for c in fast[o]["near"]) >= 12])
    still = [o for o in ops if dr[o] == {0} and len(sl[o]) > 1]
    level = take("hs", "sl", still)
    low = [o for o in ops if (not level[o]["stays"] if o in still else len(sl[o]) > 1 and (min(sl[o]) >= 6 or max(sl[o]) >= 6 and len(dr[o]) == 1))]
    if low:
        # deep は、替えてからの短い間に下がる量を DR・KSR から出す。候補が残っていれば遅い方で足りる
        known = {}
        for o in low:
            known.setdefault(o[:-1], {}).update({f"{o[-1]}.{n}": x for n, x in zip(("DR", "KR", "SL"), min(rom[o])[:3])})
        (folder / "deep_values.json").write_text(json.dumps(known), encoding="utf-8")
    deep = take("hd", "deep", low, "--values", str(folder / "deep_values.json"))
    hold = take("hh", "hold", [o for o in ops if len(rate[o]) > 1])
    attack = take("ha", "attack", ops)
    out = {}
    for o in ops:
        out[o] = {"rom": rom[o] or None, "fast": [fast[o]["near"], fast[o]["SL"]] if o in fast else None, "edge": edge[o]["DR"] if o in edge else None,
                  "sl": level[o]["SL"] if o in level else None, "deep": deep[o]["SL"] if o in deep else None,
                  "hold": hold[o]["ok"] or None if o in hold else None, "attack": attack[o]["near"] or None}
        shown = {"DR": sorted(dr[o]), "SL": sorted(sl[o]), "rate": sorted(rate[o])}
        print(f"  {o:4s} rom " + " ".join(f"{n} {v}" for n, v in shown.items()) + "".join(f" | {w} {v}" for w, v in out[o].items() if w != "rom" and v))
    if args.json:
        Path(args.json).write_text(json.dumps({"ops": out}), encoding="utf-8")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="音の途中の音色の切り替えで、隠れた DR・SL を読む")
    ap.add_argument("cmd", choices=("all", "rom", "join", "fast", "edge", "attack", "sl", "deep", "hold", "truth"))
    ap.add_argument("--port")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out")
    ap.add_argument("--takes", help="join で読む、rom の --json（カンマ区切り）")
    ap.add_argument("--patches", default=",".join(str(k) for k in range(1, 16)))
    ap.add_argument("--values", help="rom で、下がり方の答え合わせと押す長さに使う値のファイル。attack では AR・KSR を並べるだけ。hold では KSR を決めるのにも使う")
    ap.add_argument("--truths", type=int, help="答えの分かる音色の数。truth では省けば 10")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lengths", help="attack で的にしておく長さ（ミリ秒、カンマ区切り）。省けば 1〜256 を 2 倍ずつ")
    ap.add_argument("--repeat", type=int, default=2, help="attack と deep で、同じ音を鳴らす数")
    ap.add_argument("--depths", help="deep で替えるときの深さ（dB）。始め,終わり,刻み")
    ap.add_argument("--from-ar", type=int, default=3, help="attack の物差しの、いちばん遅い AR")
    ap.add_argument("--block", type=int, default=4, choices=mf.EG_BLOCKS)
    ap.add_argument("--reuse-only", action="store_true", help="録ってある録音を読み直すだけ")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    mf.REUSE_ONLY = args.reuse_only
    given_truths, args.truths = args.truths, args.truths or 10
    args.given_truths = given_truths
    if args.cmd == "join":
        return join(args)
    if not args.port or not args.out:
        ap.error("--port and --out are needed")
    if args.cmd == "fast" and given_truths and not args.port.upper().startswith("MODEL"):
        ap.error("fast --truths needs a model: on a chip the eight writes take as long as the lengths it reads")
    if args.cmd in ("all", "sl", "deep", "hold", "fast", "edge", "attack"):
        return {"all": read_all, "sl": find_sl, "deep": find_deep, "hold": find_hold, "fast": find_fast, "edge": find_edge, "attack": find_attack}[args.cmd](args)
    if args.cmd == "rom":
        names = [int(k) for k in args.patches.split(",")]
        targets, known = {k: k for k in names}, None
        if args.values:
            values = json.loads(Path(args.values).read_text(encoding="utf-8"))
            known = {k: values[str(k)] for k in names}
    else:
        rng = np.random.default_rng([args.seed, 77])
        names = [f"t{i}" for i in range(args.truths)]
        targets = known = {n: truth_voice(rng) for n in names}
    notes, _ = record(targets, rom_notes({n: slower_attack(known and known[n]) for n in names}), args)
    found, base = collect(notes, args.block)
    print("  reference: " + ", ".join(f"{k} {p} {v:.1f}" for (k, p), v in base.items()))
    out = report(found, names, slopes(args.block), known)
    if args.json:
        Path(args.json).write_text(json.dumps({"block": args.block, "ops": out}), encoding="utf-8")
    return 0


def expected(dr, kr, sl, rr, table, start, sec):
    """深さ start（dB）の減衰の段から sec 秒の (下がる量, 段)。rr は持続の段の速さ（EGT 1 なら 0）"""
    if int(start // 3) == sl:
        return table[rr, kr] * sec, "sustain"
    v, stop = table[dr, kr], 3 * sl - start
    if stop < 0 or v * sec < stop:
        return v * sec, "decay"
    return stop + table[rr, kr] * (sec - stop / v), "sustain"


def agree(op_takes, part, dr, kr, sl, rr):
    """どの回の点とも合うか"""
    for block, take in op_takes:
        table = slopes(block)
        starts = {round(table[PRIMER_DR, 0] * PRIME + d, 2) for d in (-0.6, 0.0, 0.6)}
        if sl == 0 and "decay" in (take["top"], take["key"]) or dr == 0 and sl and "sustain" in (take["top"], take["key"]):
            return False
        if sl and take["top"] and take["top"] != ("sustain" if table[dr, kr] * 0.02 > 3 * sl else "decay") and abs(table[dr, kr] * 0.02 - 3 * sl) > 1.0:
            return False
        fits = False
        for start in starts:
            good = True
            for sec, fall, left, _ in take["fall"]:
                lo, hi = (expected(dr, kr, sl, rr, table, start, max(0.0, sec + d)) for d in (-TOL_S, TOL_S))
                cap, seen = CAP[part], mark(part, start + fall, left)
                if not min(lo[0], cap) * (1 - TOL_RATE) - TOL_DB <= min(fall, cap) <= min(hi[0], cap) * (1 + TOL_RATE) + TOL_DB:
                    good = False
                elif seen and lo[1] == hi[1] and abs(sec * table[dr, kr] - (3 * sl - start)) > 1.0 and lo[1] != seen:
                    good = False
                if not good:
                    break
            fits |= good
        if not fits:
            return False
    return True


def join(args):
    """rom の回をまとめて、演算子ごとに、どの回とも合う値の集合を出す"""
    values = json.loads(Path(args.values).read_text(encoding="utf-8"))
    takes = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.takes.split(",")]
    wrong = 0
    for part in "CM":
        for k in args.patches.split(","):
            v, mine = values[k], [(t["block"], t["ops"][k + part]) for t in takes]
            ok = [(dr, kr, sl, rr) for dr in range(16) for kr in (0, 1) for sl in range(16) for rr in range(16) if agree(mine, part, dr, kr, sl, rr)]
            now = (v[part + ".DR"], v[part + ".KR"], v[part + ".SL"], 0 if v[part + ".EG"] else v[part + ".RR"])
            # 動かない（DR 0・RR 0）ときの KSR は音にも深さにも出ない
            hit = now in ok
            wrong += not hit
            pairs = sorted({c[:2] for c in ok})
            text = f"DR {pairs[0][0]}..{pairs[-1][0]}" if len(pairs) > 6 else str(pairs)
            print(f"  {k + part:4s} values DR {now[0]:2d} KSR {now[1]} SL {now[2]:2d} hold rate {now[3]:2d} {'in ' if hit else 'OUT'} | (DR, KSR) {text} SL {sorted({c[2] for c in ok})} hold rate {sorted({c[3] for c in ok})}"
                  + ("" if ok else " | " + "; ".join(f"b{b} {t['key']}/{t['top']} " + " ".join(f"{f:.1f}{'' if c > DROPPED else '='}" for _, f, c, _ in sorted(t["fall"])) for b, t in mine)), flush=True)
    print(f"  {wrong} operators whose values do not fit")
    return 0


def fast_cost(rows, dr, kr, sl, rr):
    """rows [(ブロック, 始めの深さ, 秒, 下がった量, 読める深さの限り)] と (DR, KSR, SL, 持続の段の速さ) の食い違い。共通のずれは合う所を取る"""
    best = np.inf
    for lag in FAST_LAG:
        cost = 0.0
        for low, start, sec, fall, cap in rows:
            v = slopes(low)[dr, kr]
            want = min(expected(dr, kr, sl, rr, slopes(low), start, max(0.0, sec + lag))[0], cap)
            cost += min(4.0, abs(want - min(fall, cap)) / (1.0 + 0.1 * want + min(v * 0.0003, cap / 4))) ** 2
        best = min(best, cost)
    return float(np.sqrt(best / len(rows)))


def find_fast(args):
    """速い DR。--patches は 14M のように演算子まで書く"""
    if args.given_truths:
        rng = np.random.default_rng([args.seed, 78])
        targets = {}
        for i in range(args.truths):
            name = f"t{i}{'CM'[i % 2]}"
            targets[name] = dict(truth_voice(rng), **{name[-1] + ".DR": int(rng.integers(7, 16)), name[-1] + ".SL": int(rng.integers(0, 6)), name[-1] + ".RR": int(rng.integers(1, 5))})
    else:
        targets = {n: int(n[:-1]) for n in args.patches.split(",")}
    start = {(p, i): slopes(args.block)[PRIMER_DR, 0] * s for p in "CM" for i, s in enumerate(FAST_PRIME[p])}
    drs = {"C": (PRIMER_DR, 15), "M": (0, PRIMER_DR)}
    notes = [("ref", f"ref {p}{i}", drs[p], s, 0) for p in "CM" for i, s in enumerate(FAST_PRIME[p]) for _ in range(4)] + [("ref", "ref top", (0, 0), 0.03, 0)] * 3
    notes += [(n, f"fast {n[-1]}{i} {low}", drs[n[-1]], prime, s) for n in targets for i, prime in enumerate(FAST_PRIME[n[-1]]) for low in FAST_BLOCKS for s in FAST for _ in range(2)]
    got, _ = record(targets, notes, args)
    primer = slopes(args.block)[PRIMER_DR, 0]
    level = lambda n, p, i: n[p] + primer * (n["primed"] - FAST_PRIME[p][i])
    base = {(p, i): float(np.mean([level(n, p, i) for n in got if n["kind"] == f"ref {p}{i}"])) for p, i in start}
    top = float(np.mean([n["C"] for n in got if n["kind"] == "ref top"]))
    print("  reference: " + ", ".join(f"{p}{i} {v:.1f}" for (p, i), v in base.items()))
    hits, out = 0, {}
    for name in targets:
        p, rows = name[-1], []
        for n in got:
            if n["name"] == name and (p == "C" or top - n["C"] < LOUD):
                i, low = int(n["kind"].split()[1][1]), int(n["kind"].split()[2])
                rows.append((low, start[p, i], n["real"], base[p, i] - level(n, p, i), MARKED[p] - start[p, i]))
        # 持続の段も速く動く音色（EGT 0 で RR が大きい）がある。両端の 0 と 15 だけを試すので、間の RR で SL に着く音色では候補が無くなることがある
        cost = {(dr, kr, sl): min(fast_cost(rows, dr, kr, sl, rr) for rr in (0, 15)) for dr in range(16) for kr in (0, 1) for sl in range(16)}
        best = sorted(cost, key=cost.get)
        line = cost[best[0]]
        near = [c for c in best if cost[c] < max(1.3 * line, line + 0.1)]
        pairs = {}
        for c in best:
            pairs.setdefault(c[:2], cost[c])
        for low, s0 in sorted({r[:2] for r in rows}):
            print(f"  {name} b{low} from {s0:4.1f}: " + " ".join(f"{1000 * s:.1f}ms {f:.1f}" for l, d, s, f, _ in sorted(rows) if (l, d) == (low, s0)))
        say = ""
        if args.given_truths:
            v = targets[name]
            want = (v[p + ".DR"], v[p + ".KR"], v[p + ".SL"])
            hits += want in near
            say = f" | truth {want} {'in' if want in near else 'OUT'} {cost[want]:.2f}"
        print(f"    {name}: (DR, KSR, SL) {best[0]} {line:.2f}; near (DR, KSR) {sorted({c[:2] for c in near})} SL {sorted({c[2] for c in near})}; "
              + ", ".join(f"{k} {v:.2f}" for k, v in list(pairs.items())[:5]) + say)
        out[name] = {"near": sorted({c[:2] for c in near}), "SL": sorted({c[2] for c in near})}
    save(args, out)
    if args.given_truths:
        print(f"  {hits} of {len(targets)} truths inside the near set")
    return 0


def edge_speed(falls, gaps, part):
    """{長さ: [下がった量]} と {長さ: 実際の間（秒）} から dB/秒。使える点が無ければ None"""
    low, high = EDGE_USE[part]
    got = [np.log2(np.median(v) / gaps[k]) for k, v in falls.items() if gaps.get(k) and v and low < np.median(v) < high]
    return 2 ** float(np.median(got)) if got else None


def above(mine, other):
    """mine の点が other の点より深い割合（1dB の内は半分と数える）。読める幅をはみ出した点も順位としては使える。同じ速さなら 0.5"""
    d = np.subtract.outer(mine, other)
    return float(np.mean(np.where(np.abs(d) < 1.0, 0.5, d > 0)))


def save(args, ops):
    if args.json:
        Path(args.json).write_text(json.dumps({"block": args.block, "ops": ops}), encoding="utf-8")


def find_edge(args):
    """DR 12 以上を分ける。--patches は 1M のように演算子まで書く"""
    rng = np.random.default_rng([args.seed, 79])
    targets = {n: int(n[:-1]) for n in args.patches.split(",") if n[-1] in "CM"}
    sides = sorted({n[-1] for n in targets}) or ["C", "M"]
    truths = {f"t{i}{sides[i % len(sides)]}": (int(rng.integers(11, 16)), int(rng.integers(2))) for i in range(args.given_truths or 0)}
    keys = [(b << 1) | hi for b, hi in EDGE_KEYS]
    drs = {"C": (PRIMER_DR, 15), "M": (0, PRIMER_DR)}
    parts = sorted({n[-1] for n in [*targets, *truths]})
    notes = [("ref", "ref " + p, drs[p], FAST_PRIME[p][0], 0) for p in parts for _ in range(6)]
    notes += [(f"ref{dr}{p}", f"edge {p} {k} {dr} 0", drs[p], FAST_PRIME[p][0], s) for p in parts for dr in range(12, 16) for k in keys for s in EDGE for _ in range(4)]
    notes += [(n, f"edge {n[-1]} {k} {dr} {kr}", drs[n[-1]], FAST_PRIME[n[-1]][0], s) for n, (dr, kr) in [*[(n, (0, 0)) for n in targets], *truths.items()] for k in keys for s in EDGE for _ in range(6)]
    got, _ = record(targets, notes, args)
    primer = slopes(args.block)[PRIMER_DR, 0]
    level = lambda n, p: n[p] + primer * (n["primed"] - FAST_PRIME[p][0])
    base = {p: float(np.mean([level(n, p) for n in got if n["kind"] == "ref " + p])) for p in parts}
    falls, late = defaultdict(lambda: defaultdict(list)), 0
    for n in got:
        if n["name"] == "ref":
            continue
        if abs(n["real"] - n["length"]) > 1e-6:       # 遅れの記録が付いた書き込みが混じると、間が 1ms の単位で狂う
            late += 1
            continue
        p = n["name"][-1]
        falls[n["name"], int(n["kind"].split()[2])][n["length"]].append(base[p] - level(n, p))
    print(f"  {late} notes dropped for a late write")
    speeds = {}
    for p in parts:
        for k in keys:
            gaps = {}
            for s in EDGE:
                use = [np.median(falls[f"ref{dr}{p}", k][s]) / speed(4 * dr + (k >> 2)) for dr in range(12, 16)
                       if falls[f"ref{dr}{p}", k][s] and EDGE_USE[p][0] < np.median(falls[f"ref{dr}{p}", k][s]) < EDGE_USE[p][1]]
                gaps[s] = float(np.median(use)) if use else None
            print(f"  {p} key {k}: gap " + ", ".join(f"{1000 * s:.1f}->{1000 * g:.2f}ms" if g else f"{1000 * s:.1f}->-" for s, g in gaps.items()))
            for name in [f"ref{dr}{p}" for dr in range(12, 16)] + [n for n in [*targets, *truths] if n[-1] == p]:
                speeds[name, k] = edge_speed(falls[name, k], gaps, p)
    hits, ranked, out = 0, 0, {}
    for name in [n for p in parts for n in [f"ref{dr}{p}" for dr in range(12, 16)]] + [*targets, *truths]:
        have = [(k, speeds[name, k]) for k in keys if speeds[name, k]]
        for k in keys:
            print(f"  {name} key {k}: " + " ".join(f"{1000 * s:.1f}ms " + "/".join(f"{f:.0f}" for f in sorted(falls[name, k][s])) for s in EDGE) + (f" -> {speeds[name, k]:.0f} dB/s" if speeds[name, k] else ""))
        cost = {(dr, kr): float(np.sqrt(np.mean([np.log2(v / speed(4 * dr + (k if kr else k >> 2))) ** 2 for k, v in have]))) for dr in range(8, 16) for kr in (0, 1)} if have else {}
        best = sorted(cost, key=cost.get)[:4]
        # 速さが数にならないほど速い演算子のための、もう 1 つの読み。KSR の効かない側だけなので DR だけが出る
        ranks = {dr: float(np.mean([above(falls[name, keys[0]][s], falls[f"ref{dr}{name[-1]}", keys[0]][s]) for s in EDGE if s <= 0.001 and falls[name, keys[0]][s] and falls[f"ref{dr}{name[-1]}", keys[0]][s]])) for dr in range(12, 16)}
        reading = None if ranks[12] < 0.37 else min(ranks, key=lambda dr: abs(ranks[dr] - 0.5))
        near = "slower than DR 12" if reading is None else f"DR {reading}"
        if name in targets:
            out[name] = {"DR": list(range(12)) if reading is None else [reading]}
        if name in truths:
            ranked += near == (f"DR {truths[name][0]}" if truths[name][0] > 11 else "slower than DR 12")
        print(f"    {name}: deeper than " + ", ".join(f"DR {dr} {v:.2f}" for dr, v in ranks.items()) + f" -> {near}" + (f" | truth {truths[name]}" if name in truths else ""))
        say = ""
        if name in truths and cost:
            want = truths[name]
            good = cost[want] <= cost[best[0]] + 1e-9
            hits += good
            say = f" | truth {want} {'first' if good else 'NOT first'} {cost[want]:.2f}"
        print(f"    {name}: " + (", ".join(f"{c} {cost[c]:.2f}" for c in best) or "nothing readable") + say)
    save(args, out)
    if truths:
        print(f"  {hits} of {len(truths)} truths first by speed, {ranked} by rank")
    return 0


def climb(rows, part):
    """[(長さ, 深さ)] から {長さ: 深さの中央}。読めない深さは限りに揃える"""
    out = defaultdict(list)
    for sec, depth in rows:
        out[sec].append(min(max(depth, 0.0), ATTACK_DEEP[part]))
    return {k: float(np.median(v)) for k, v in out.items()}


def attack_cost(mine, refs, part, ar, kr):
    """上がり方の食い違い（dB）。mine は {的の間のキー: {長さ: 深さ}}、refs は {(演算子, キー, AR, KSR): {長さ: 深さ}}。KSR の効かないキーでは、どちらの KSR も同じ物差しと比べる"""
    e = []
    for low, curve in mine.items():
        ref = refs[part, low, ar, kr if low else 0]
        if min(curve.values()) > ATTACK_DEEP[part] - 0.1:       # 一度も上がらない（AR 15 や、KSR で速さが上限に着いた AR 14）
            e += [curve[s] - ref[s] for s in curve if s in ref]
            continue
        # 上がりきった後は的の DR で下がる。いちばん浅い点は、下がり始めた分だけ物差しより深くてよく、それより長い点は使わない。後の点が下がっていなければ、まだ上がりきっていない
        turn = max(s for s in curve if curve[s] <= min(curve.values()) + LEFT)
        e += [curve[s] - ref[s] for s in curve if s < turn and s in ref]
        if turn in ref:
            e.append(curve[turn] - ref[turn] if turn == max(curve) else min(0.0, curve[turn] - ref[turn]))
    return float(np.sqrt(np.mean(np.square(e))))


def find_attack(args):
    """AR。--patches は 5M のように演算子まで書く"""
    rng = np.random.default_rng([args.seed, 80])
    names = [n for n in args.patches.split(",") if n[-1] in "CM"]
    targets = {n: int(n[:-1]) for n in names}
    sides = sorted({n[-1] for n in names}) or ["C", "M"]
    truths = {f"t{i}{sides[i % len(sides)]}": (int(rng.integers(args.from_ar, 16)), int(rng.integers(2))) for i in range(args.given_truths or 0)}
    keys = [(b << 1) | hi for b, hi in EDGE_KEYS]
    ars = range(args.from_ar, 16)
    prime = 0.03
    lengths = [float(v) / 1000 for v in args.lengths.split(",")] if args.lengths else [*(ATTACK_SHORT if args.port.upper().startswith("MODEL") else []), *ATTACK]
    notes = [("ref", f"attack {p} {keys[0]} 15 0", (0, 0), prime, 0.02) for p in sides for _ in range(4)]
    notes += [(f"ref{ar} {kr}{p}", f"attack {p} {k} {ar} {kr}", (0, 0), prime, s) for p in sides for ar in ars for k in keys for kr in ((0, 1) if k else (0,)) for s in lengths for _ in range(args.repeat)]
    notes += [(n, f"attack {n[-1]} {k} {ar} {kr}", (0, 0), prime, s) for n, (ar, kr) in [*[(n, (0, 0)) for n in names], *truths.items()] for k in keys for s in lengths for _ in range(args.repeat)]
    got, _ = record(targets, notes, args)
    top = {p: float(np.median([n[p] for n in got if n["name"] == "ref" and n["kind"].split()[1] == p])) for p in sides}
    loud = float(np.median([n["C"] for n in got if n["name"] == "ref" and n["kind"].split()[1] == "M"])) if "M" in sides else 0.0
    rows, late = defaultdict(list), 0
    for n in got:
        p, low = n["kind"].split()[1:3]
        if n["name"] == "ref" or p == "M" and loud - n["C"] > LOUD:
            continue
        if abs(n["real"] - n["length"]) > 0.1 * n["length"] + 1e-6:      # 遅れの記録が付いて、長さが変わった音
            late += 1
            continue
        rows[n["name"], int(low)].append((n["length"], top[p] - n[p]))
    print(f"  0dB: " + ", ".join(f"{p} {v:.1f}" for p, v in top.items()) + f"; {late} notes dropped for a late write")
    refs = {(name[-1], low, *map(int, name[3:-1].split())): climb(v, name[-1]) for (name, low), v in rows.items() if name.startswith("ref")}
    if args.lengths:
        for (p, low, ar, kr), curve in sorted(refs.items()):
            print(f"  ref {p} key {low} AR {ar} KSR {kr}: " + " ".join(f"{1000 * s:.3g}ms {d:.1f}" for s, d in sorted(curve.items())))
    known = json.loads(Path(args.values).read_text(encoding="utf-8")) if args.values else {}
    out, hits, wide = {}, 0, []
    for name in [*names, *truths]:
        p = name[-1]
        mine = {low: climb(v, p) for (n, low), v in rows.items() if n == name}
        cost = {(ar, kr): attack_cost(mine, refs, p, ar, kr) for ar in ars for kr in (0, 1)}
        best = sorted(cost, key=cost.get)
        near = [c for c in best if cost[c] < cost[best[0]] + 1.0]
        for low in sorted(mine):
            print(f"  {name} key {low}: " + " ".join(f"{1000 * s:.3g}ms {d:.1f}" for s, d in sorted(mine[low].items())))
        say = ""
        if name in truths:
            hits += truths[name] in near
            wide.append(len({c[0] for c in near}))
            say = f" | truth {truths[name]} {'in' if truths[name] in near else 'OUT'} {cost[truths[name]]:.1f}"
        elif name[:-1] in known:
            v = known[name[:-1]]
            now = (v[p + ".AR"], v[p + ".KR"])
            say = f" | values {now} {'in' if now in near else 'OUT'} {cost.get(now, np.nan):.1f}"
        print(f"    {name}: near (AR, KSR) {near}; " + ", ".join(f"{c} {cost[c]:.1f}" for c in best[:4]) + say)
        out[name] = {"near": near, "cost": [[*c, cost[c]] for c in best[:8]]}
        # 速い AR は、ほとんどの音で上がりきるので中央値が同じになる。いちばん短い長さの、KSR の効かないキーで、上がりきらずに残った音の数を比べる
        if args.repeat >= 8 and best[0][0] in (12, 13, 14) and cost[best[0]] < 1.5:
            left = {n: [int(d > LEFT) for s, d in rows[n, keys[0]] if s == min(lengths)] for n in [name, *(f"ref{ar} 0{p}" for ar in (12, 13, 14))]}
            out[name]["left"] = {n: [sum(v), len(v)] for n, v in left.items()}
            print(f"      notes left more than {LEFT} dB short at the shortest length: " + ", ".join(f"{n} {sum(v)}/{len(v)}" for n, v in left.items()))
    if truths:
        print(f"  {hits} of {len(truths)} truths inside the near set; different ARs in each set: {wide}")
    if args.json:
        Path(args.json).write_text(json.dumps(out), encoding="utf-8")
    return 0


def find_hold(args):
    """持続の段の速さ。--patches は 6M のように演算子まで書く"""
    rng = np.random.default_rng([args.seed, 81])
    targets = {n: int(n[:-1]) for n in args.patches.split(",") if n[-1] in "CM"}
    # 実チップの台では、ユーザー音色に替える 8 個の書き込みに数 ms かかり、RR 8 以上で KSR 1 の音色では、KSR の効いている長さが短く出る
    fastest = 9 if args.port.upper().startswith("MODEL") else 7
    for i in range(args.given_truths or 0):
        name = f"t{i}{'CM'[i % 2]}"
        targets[name] = dict(truth_voice(rng), **{name[-1] + ".EG": int(rng.integers(4) == 0), name[-1] + ".RR": int(rng.integers(0, fastest + 1)), name[-1] + ".SL": int(rng.integers(16)),
                                                  "MC"[i % 2] + ".DR": int(rng.integers(0, 5))})
    kinds = {"C": ("hold C",), "M": ("hold M s", "hold M d")}
    parts = sorted({n[-1] for n in targets})
    prime = 0.04
    notes = [("ref", k, None, prime, 0) for p in parts for k in kinds[p] for _ in range(4)]
    notes += [(n, k, None, prime, s) for n in targets for k in kinds[n[-1]] for s in HOLD_LENGTHS]
    got, _ = record(targets, notes, args)
    base = {(k, p): float(np.median([n[p] for n in got if n["name"] == "ref" and n["kind"] == k])) for part in parts for k in kinds[part] for p in "CM"}
    print("  reference: " + ", ".join(f"{k} {v:.1f}" for (k, p), v in base.items() if p == k.split()[1]))
    known = json.loads(Path(args.values).read_text(encoding="utf-8")) if args.values else {}
    table, out, hits = slopes(args.block), {}, 0
    for name, target in targets.items():
        p = name[-1]
        rows = sorted((n["real"], base[n["kind"], p] - n[p], n[p + "_fall"], n["primed"]) for n in got if n["name"] == name and (p == "C" or base[n["kind"], "C"] - n["C"] < LOUD))
        v = target if isinstance(target, dict) else known.get(name[:-1])
        ok = fit(rows, table, CAP[p]) if rows else []
        kr = v[p + ".KR"] if v else None
        # KSR が分かっていれば、その側だけを残す。速さ 0 では KSR を問わない
        rates = sorted({r for r, k in ok if kr is None or k == kr or r == 0})
        say = ""
        if v:
            want = 0 if v[p + ".EG"] else v[p + ".RR"]
            hits += want in rates
            say = f" | {'truth' if target is v else 'values'} EGT {v[p + '.EG']} RR {v[p + '.RR']} KSR {kr} {'in' if want in rates else 'OUT'}"
        print(f"  {name:4s} " + " ".join(f"{1000 * s:.0f}ms {f:.1f}" for s, f, _, _ in rows) + f" | hold rate {rates}{say}")
        out[name] = {"rows": rows, "rates": rates, "ok": ok}
    if known or args.given_truths:
        print(f"  {hits} of {len(targets)} inside")
    if args.json:
        Path(args.json).write_text(json.dumps({"block": args.block, "ops": out}), encoding="utf-8")
    return 0


def deep_cost(rows, part, v, sl, table):
    """深さと段の並びが SL sl と食い違う音の (数, 数えた音の数)"""
    bad = used = 0
    for start, sec, stopped in rows:
        want = set()
        for d in (-DEEP_EDGE, 0.0, DEEP_EDGE):
            down, stage = expected(v[part + ".DR"], v[part + ".KR"], sl, 0, table, start + d, sec)
            # 的の DR で 45〜48dB の段に着いた音は、読み取りの音色の SL 15 で持続の段に移る。通り過ぎた音は移らない
            want.add("sustain" if int((start + d + down) // 3) == 15 else stage)
        if len(want) == 1:
            used += 1
            bad += int(stopped != (want == {"sustain"}))
    return bad, used


def find_deep(args):
    """深い SL。--patches は 13C のように演算子まで書く。DR・KSR は値のファイルのものを使う。t14C のような名前は、その SL・DR 2 のユーザー音色（物差し）"""
    rng = np.random.default_rng([args.seed, 82])
    known = json.loads(Path(args.values).read_text(encoding="utf-8")) if args.values else {}
    targets = {n: dict(READER, **{n[-1] + ".SL": int(n[1:-1]), n[-1] + ".DR": 2}) if n[0] == "t" else int(n[:-1]) for n in args.patches.split(",") if n[-1] in "CM"}
    voices = {n: v if isinstance(v, dict) else known[n[:-1]] for n, v in targets.items()}
    for i in range(args.given_truths or 0):
        name = f"u{i}{'CM'[i % 2]}"
        targets[name] = voices[name] = dict(truth_voice(rng), **{name[-1] + ".SL": int(rng.integers(7, 16)), name[-1] + ".DR": int(rng.integers(0, 5))})
    for n, voice in voices.items():
        if not all(isinstance(voice[f"{n[-1]}.{f}"], int) for f in ("DR", "KR")):
            raise SystemExit(f"{n}: the DR and KSR have to be decided first")
    v = slopes(args.block)[PRIMER_DR, 0]
    depths = [float(d) for d in args.depths.split(",")] if args.depths else (DEEP_FROM, DEEP_TO, DEEP_STEP)
    drs = {"C": (PRIMER_DR, 15), "M": (0, PRIMER_DR)}
    parts = sorted({n[-1] for n in targets})
    notes = [("ref", "deep " + p, drs[p], 24.0 / v, 0) for p in parts for _ in range(4)]
    notes += [(n, "deep " + n[-1], drs[n[-1]], float(d) / v, 0.02) for n in targets for d in np.arange(*depths) for _ in range(args.repeat)]
    got, _ = record(targets, notes, args)
    top = {p: float(np.median([n[p] + v * n["primed"] for n in got if n["name"] == "ref" and n["kind"] == "deep " + p])) for p in parts}
    table, out, hits = slopes(args.block), {}, 0
    for name in targets:
        p, voice = name[-1], voices[name]
        rows = sorted((v * n["primed"], n["real"], n[p + "_fall"] > DROPPED) for n in got if n["name"] == name)
        # 替えた後の深さが、下ごしらえと的の DR から出る深さと合わなければ、段の判定も使えない
        seen = sorted((v * n["primed"], float(top[p] - n[p]), float(n[p + "_fall"])) for n in got if n["name"] == name)
        cost = {sl: deep_cost(rows, p, voice, sl, table) for sl in range(16)}
        least = min(b for b, _ in cost.values())
        best = [sl for sl, (b, _) in cost.items() if b == least]
        print(f"  {name:4s} " + " ".join(f"{a:.0f}{'=' if f > DROPPED else 'v'}" for a, d, f in seen))
        # 40dB より深いキャリアは、チップの出力が数段分しか無く、1 音ごとの落ち方は数 dB 揺れる。同じ深さを何度も鳴らしたときは平均で見る
        if args.repeat >= 6:
            fall = [f for a, d, f in seen]
            print(f"       mean fall {np.mean(fall):+.1f} ± {np.std(fall, ddof=1) / len(fall) ** 0.5:.1f} dB over {len(fall)} notes")
        say = f"{'truth' if targets[name] is voice else 'values'} SL {voice[p + '.SL']} {'in' if voice[p + '.SL'] in best else 'OUT'}"
        hits += voice[p + ".SL"] in best
        print(f"       SL {best}: {least} of {cost[best[0]][1]} notes do not fit; " + ", ".join(f"{sl}: {b}" for sl, (b, _) in cost.items()) + f" | {say}")
        if 15 in best and min(best) < 6:
            print("       it stops at no depth: SL 15, or a level above the first depth that it has passed already. rom or sl tells them apart")
        out[name] = {"SL": best, "cost": {sl: b for sl, (b, _) in cost.items()}, "seen": seen}
    print(f"  {hits} of {len(targets)} inside")
    if args.json:
        Path(args.json).write_text(json.dumps({"block": args.block, "ops": out}), encoding="utf-8")
    return 0


def untouched(depths):
    """替えた深さが 1 つも中に入らなかった SL（段の境目から DEEP_EDGE dB の内は数えない）"""
    return [sl for sl in range(16) if not any(3 * sl + DEEP_EDGE < d < 3 * sl + 3 - DEEP_EDGE for d in depths)]


def find_sl(args):
    """DR 0 の演算子の SL。--patches は 9M のように演算子まで書く。t5 のような名前は、その SL・DR 0 のユーザー音色（道具の確かめ）"""
    targets, notes = {}, [("ref", "ref " + p, (PRIMER_DR, 15) if p == "C" else (0, PRIMER_DR), PRIME, 0) for p in "CM" for _ in range(3)]
    for name in args.patches.split(","):
        part, body = name[-1], name[:-1]
        targets[name] = dict(READER, **{part + ".SL": int(body[1:])}) if body[0] == "t" else int(body)
        drs = (PRIMER_DR, 15) if part == "C" else (0, PRIMER_DR)
        notes += [(name, part, drs, s, 0.02) for s in np.arange(0.012, 0.012 + 0.38, 0.013)]
    got, _ = record(targets, notes, args)
    out = {}
    for name in targets:
        part = name[-1]
        v = slopes(args.block)[PRIMER_DR, 0]
        # 0dB の音では、浅いモジュレータが折り返して基準にならない。下ごしらえの深さから戻す
        top = np.mean([n[part] + v * n["primed"] for n in got if n["kind"] == "ref " + part])
        rows = sorted((float(top - n[part]), n[part + "_fall"]) for n in got if n["name"] == name)
        rows = [(d, mark(part, d, f)) for d, f in rows if d <= MARKED[part]]
        print(f"  {name}: " + " ".join(f"{d:.1f}{'=' if s == 'sustain' else 'v'}" for d, s in rows))
        stop = [d for d, s in rows if s == "sustain"]
        out[name] = {"stays": stop, "SL": sorted({int(d // 3) for d in stop}) or untouched([d for d, _ in rows])}
        print(f"    stays at {', '.join(f'{d:.1f}' for d in stop) or 'none'} dB -> SL {out[name]['SL']}")
    save(args, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
