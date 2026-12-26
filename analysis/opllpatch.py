"""OPLL の音色（ユーザー音色のレジスタ 00h〜07h の 8 バイト）と、パラメータの組との行き来。

パラメータの名前は「演算子.名前」。演算子は M（モジュレータ）と C（キャリア）。
DC・DM は波形の半波整流（DC がキャリア、DM がモジュレータ）、FB はモジュレータの帰還。
"""
# 名前 → (レジスタ, ビットの位置, ビット数)
FIELDS = {
    "M.AM": (0, 7, 1), "M.PM": (0, 6, 1), "M.EG": (0, 5, 1), "M.KR": (0, 4, 1), "M.ML": (0, 0, 4),
    "C.AM": (1, 7, 1), "C.PM": (1, 6, 1), "C.EG": (1, 5, 1), "C.KR": (1, 4, 1), "C.ML": (1, 0, 4),
    "M.KSL": (2, 6, 2), "M.TL": (2, 0, 6),
    "C.KSL": (3, 6, 2), "C.DC": (3, 4, 1), "M.DM": (3, 3, 1), "M.FB": (3, 0, 3),
    "M.AR": (4, 4, 4), "M.DR": (4, 0, 4),
    "C.AR": (5, 4, 4), "C.DR": (5, 0, 4),
    "M.SL": (6, 4, 4), "M.RR": (6, 0, 4),
    "C.SL": (7, 4, 4), "C.RR": (7, 0, 4),
}


def size(name):
    return 1 << FIELDS[name][2]


def encode(params):
    """{名前: 値} → 8 バイト。使われていないビット（03h の b5）は 0"""
    regs = [0] * 8
    for name, (reg, shift, bits) in FIELDS.items():
        value = params[name]
        if not 0 <= value < (1 << bits):
            raise ValueError(f"{name}={value} out of range")
        regs[reg] |= value << shift
    return bytes(regs)


def decode(regs):
    return {name: (regs[reg] >> shift) & ((1 << bits) - 1) for name, (reg, shift, bits) in FIELDS.items()}


def random_patch(rng, min_car_ar=1):
    """一様な乱数の音色。キャリアの AR が 0 だと音が立たないので、min_car_ar 以上にする"""
    params = {name: rng.randrange(size(name)) for name in FIELDS}
    params["C.AR"] = rng.randrange(min_car_ar, 16)
    return params


def neighbors(params, name):
    """name だけを 1 段ずらした値（範囲の中の ±1）"""
    v = params[name]
    return [u for u in (v - 1, v + 1) if 0 <= u < size(name)]
