"""pairdiff.py の対の録音を読む、2 つの道具（pairdiff.py env・limit から呼ぶ）。

env: 内蔵音色とユーザー音色の対を、模型を使わず録音どうしで揃え、短い時間の窓ごとに電力の比（dB）を対ごとに出す。対の平均を誤差で割った 2 乗の平均（χ²/n）を
音色ごとに出し、内蔵音色どうしの対（record --null）の同じ数と比べる。波形の引き算（now）は、音ごとに波形が変わる音色（帰還の強い音）で雑音に埋もれるが、
電力の比は波形の違いに左右されないので、エンベロープの小さな違い（窓の平均で 0.01dB の桁）が見える。
limit: now の「差が残る」の線（OVER_DB）を、内蔵音色どうしの対から決める。対ごとの差の符号を無作為に入れ替えて偶然の標本を作り、音色ごとに、短い音か長い音の
どこか 1 か所でも線を越える率を数える。どのチップでも RATE 以下になる組の中で、短い音と長い音の線の和が最も小さいものを選ぶ（同じなら短い音の線が小さい方）。
"""
import json
from pathlib import Path

import numpy as np

import modelhead as mh
import pairdiff as p

# 窓の境目（秒。キーオンから）。押す長さと離した後の区切り（pairdiff.TAKES）を、窓の境目に含める
EDGES = {"S": np.array([0, 1, 2, 3.5, 5, 7, 9.5, 12, 15, 18, 22, 27, 33, 41, 51, 64, 80, 100, 125, 155, 180, 186, 194, 205, 220, 238]) / 1000,
         "L": np.array([0, 5, 10, 20, 35, 60, 100, 150, 220, 300, 400, 520, 650, 800, 1000, 1200, 1400, 1600, 1610, 1630, 1660, 1700, 1780]) / 1000}
HIGHPASS = 60.0                      # Hz。RE1 の台の段差（時定数 8.5ms）と直流を除く。4 次の形
LEVEL = -25.0                        # 山の窓よりこれ以上小さい窓は数えない（dB）
FROM = 0.002                         # この秒数より前の窓は数えない（RE1 の段差の頭）
SPREAD = 0.01                        # 対の平均の誤差に足す、見込みの揺れ（dB）
FAR = 5.0                            # 窓ごとの中央値からの離れ方が、対の中央値のこの倍を超えた対は、揃え損ないとして外す
RANGES = ((0, 2), (2, 7), (7, 15), (15, 27), (27, 51), (51, 80), (80, 125), (125, 180))   # 短い音の要約の区切り（ms）
FLIPS = 60                           # limit の、1 音色あたりの偶然の標本の数
RATE = 0.05                          # limit の、音色の単位で偶然に越えてよい率
GRID = {"S": np.arange(8.0, 12.01, 0.5), "L": np.arange(6.0, 10.01, 0.5)}


def ratios(pairs, length):
    """対の並び [(内蔵, ユーザー)] から、窓ごとの (平均 dB, 誤差 dB, ユーザー音色の大きさ dB, 使った対の数)。大きさは最も大きい窓を 0 とする"""
    n = min(len(q) for pair in pairs for q in pair)
    win = np.zeros(n)
    win[int((p.PRE + 0.0005) * mh.RATE):int((p.PRE + p.TAKES[length][1]) * mh.RATE)] = 1
    nfft = 1 << int(np.ceil(np.log2(2 * n + 2 * p.SEARCH)))
    # 録音どうしで揃える。模型に揃えると、同じ波形が続く音で 1〜2 周期ずれて揃うことがある
    ref = pairs[0][1][:n]
    for _ in range(3):
        F = np.fft.rfft(ref * win, nfft)
        al = [(p.aligned(q, ref, win, nfft, F), p.aligned(r, ref, win, nfft, F)) for q, r in pairs]
        ref = np.median([z for pair in al for z in pair], axis=0)
    f = np.fft.rfftfreq(nfft, 1 / mh.RATE)
    H = 1 / (1 + (HIGHPASS / np.maximum(f, 1e-6)) ** 4)

    def hp(q):
        return np.fft.irfft(np.fft.rfft(q, nfft) * H, nfft)[:n]
    A, U = np.array([hp(q) for q, _ in al]), np.array([hp(r) for _, r in al])
    e = ((p.PRE + EDGES[length]) * mh.RATE).astype(int)
    e = e[e <= n]
    pa = np.array([(A[:, i:j] ** 2).mean(axis=1) for i, j in zip(e, e[1:])])
    pu = np.array([(U[:, i:j] ** 2).mean(axis=1) for i, j in zip(e, e[1:])])
    d = 10 * np.log10(pa / pu)
    far = np.median(np.abs(d - np.median(d, axis=1, keepdims=True)), axis=0)
    d = d[:, far <= FAR * np.median(far) + 0.01]
    level = 10 * np.log10(pu.mean(axis=1) / pu.mean(axis=1).max())
    return d.mean(axis=1), d.std(axis=1, ddof=1) / np.sqrt(d.shape[1]), level, d.shape[1]


def score(rows, length):
    """rows は高さごとの ratios の結果。(χ²/n, 数えた窓の数, 区切りごとの (平均, 誤差) の並び)"""
    E = EDGES[length]
    chi, cnt = 0.0, 0
    parts = []
    for a, b in (RANGES if length == "S" else ((x * 1000, y * 1000) for x, y in zip(E[:-1:3], E[3::3]))):
        num = den = 0.0
        for mean, err, level, _ in rows:
            for x, y, m, s, v in zip(E * 1000, E[1:] * 1000, mean, err, level):
                if x >= a and y <= b and v > LEVEL:
                    w = 1 / (s * s + SPREAD ** 2)
                    num, den = num + w * m, den + w
        parts.append((a, b, num / den if den else np.nan, den ** -0.5 if den else np.nan))
    for mean, err, level, _ in rows:
        for x, m, s, v in zip(E, mean, err, level):
            if x >= FROM and v > LEVEL:
                chi += m * m / (s * s + SPREAD ** 2)
                cnt += 1
    return chi / max(cnt, 1), cnt, parts


def takes_of(recs, patches, length=None):
    """録音を読み、{(番号, 高さ): 対の並び}・{番号: 値}・長さ・内蔵どうしか。同じ番号を違う値で録った録音や、始めの音色の違う録音は混ぜない"""
    takes, used, null, begun = {}, {}, None, []
    for rec in recs:
        meta = json.loads(Path(rec).with_suffix(".notes.json").read_text(encoding="utf-8"))
        if length and meta["length"] != length:
            continue
        length = meta["length"]
        null = bool(meta.get("null")) if null is None else null
        begun.append(meta.get("first"))
        if begun[0] != begun[-1]:
            raise SystemExit(f"{rec}: started from another voice than the other recordings")
        if bool(meta.get("null")) != null:
            raise SystemExit(f"{rec}: built-in vs built-in recordings and built-in vs user recordings are mixed")
        for k in patches:
            if str(k) in meta["voices"] and used.setdefault(k, meta["voices"][str(k)]) != meta["voices"][str(k)]:
                raise SystemExit(f"{rec}: patch {k} was recorded with other values than in the other recordings")
        for key, v in p.load(rec, length, meta["plan"], (meta.get("first") or (0, 0.0))[1]).items():
            if key[0] in patches:
                takes.setdefault(key, []).extend(v)
    return takes, used, length, bool(null)


def env(recs, patches, null_recs=(), out=None, log=print):
    """音色ごとの χ²/n を出す。null_recs（内蔵どうし）があれば並べ、本番がそのどれよりも大きい音色に印を付ける"""
    result = {}
    for kind, files in (("pair", recs), ("null", null_recs)):
        if not files:
            continue
        takes, used, length, null = takes_of(files, patches)
        if null != (kind == "null"):
            raise SystemExit(f"{'--null-rec' if kind == 'null' else '--rec'} needs {'built-in vs built-in' if kind == 'null' else 'built-in vs user'} recordings")
        for k in patches:
            rows = [ratios(takes[k, b], length) for b in sorted(b for kk, b in takes if kk == k)]
            if rows:
                chi, cnt, parts = score(rows, length)
                result.setdefault(k, {})[kind] = {"chi2": chi, "windows": cnt, "pairs": min(r[3] for r in rows), "parts": parts}
    top = max((r["null"]["chi2"] for r in result.values() if "null" in r), default=None)
    for k, r in sorted(result.items()):
        a = r.get("pair")
        line = f"{k:2d}: " + (f"chi2/n {a['chi2']:5.1f} over {a['windows']} windows, pairs {a['pairs']}" if a else "no pair recording")
        if "null" in r:
            line += f" | built-in vs built-in {r['null']['chi2']:.1f}"
        if a and top is not None and a["chi2"] > top:
            line += "   <- larger than every built-in vs built-in patch"
        log(line)
        if a:
            log("      built-in/user dB: " + " ".join(f"{x:g}-{y:g}ms {m:+.3f}±{s:.3f}" for x, y, m, s in a["parts"] if not np.isnan(m)))
    if top is not None:
        log(f"largest chi2/n of the built-in vs built-in patches: {top:.1f}")
    if out:
        Path(out).write_text(json.dumps({str(k): v for k, v in result.items()}, default=float), encoding="utf-8")
    return result


def flip_maxima(patch, rng, floor=None):
    """Patch（内蔵どうしの対）の差の符号を FLIPS 通り入れ替え、通りごとに、全部の高さ × 区間で「差 − max(雑音, 床)」の最大を出す"""
    floor = p.NOISE_FLOOR if floor is None else floor
    out = np.full(FLIPS, -np.inf)
    for b in patch.blocks:
        d, top = patch.pairs[b], patch.data[b][2].max()
        s = rng.choice([-1.0, 1.0], (FLIPS, len(d)))
        m = s @ d / len(d)
        bare = p.without_step(m)
        var = ((d ** 2).sum(axis=0)[None] - len(d) * m ** 2) / (len(d) - 1) / len(d)
        for q, r in zip(patch.edges, patch.edges[1:]):
            diff = 10 * np.log10((bare[:, q:r] ** 2).mean(axis=1) / top)
            noise = 10 * np.log10(var[:, q:r].mean(axis=1) / top)
            out = np.maximum(out, diff - np.maximum(noise, floor))
    return out


def limit_samples(values_name, recs, patches, gain, workers, seed=7, log=print):
    """内蔵どうしの録音から、音色ごと・長さごとの偶然の標本（flip_maxima）。{"chip": 名前, "S": {番号: [...]}, "L": {...}}"""
    rng = np.random.default_rng(seed)
    out = {"chip": values_name}
    for length in p.TAKES:
        takes, used, _, null = takes_of(recs, patches, length)
        if not takes:
            continue
        if not null:
            raise SystemExit("limit needs built-in vs built-in recordings (pairdiff.py record --null)")
        for k in patches:
            if any(kk == k for kk, _ in takes):
                pt = p.Patch(used[k], k, {key: v for key, v in takes.items() if key[0] == k}, length, gain, workers)
                out.setdefault(length, {})[str(k)] = flip_maxima(pt, rng).round(3).tolist()
                log(f"  {values_name} {length} {k}: largest {max(out[length][str(k)]):.1f} dB over the noise", )
    return out


def choose(samples, log=print):
    """samples は limit_samples の結果の並び（チップごと）。(短い音の線, 長い音の線, 最も悪いチップの率)。格子を全部出す"""
    best = None
    log("worst chip rate (%) by the line for the short notes (rows) and the long notes (columns " + " ".join(f"{v:g}" for v in GRID["L"]) + ")")
    for S in GRID["S"]:
        cells = []
        for L in GRID["L"]:
            worst = 0.0
            for chip in samples:
                ks = sorted(set(chip.get("S", {})) & set(chip.get("L", {})), key=int)
                if not ks:
                    continue
                hit = np.concatenate([(np.array(chip["S"][k]) > S) | (np.array(chip["L"][k]) > L) for k in ks])
                worst = max(worst, hit.mean())
            cells.append(f"{100 * worst:5.1f}")
            if worst <= RATE and (best is None or (S + L, S) < (best[0] + best[1], best[0])):
                best = (float(S), float(L), float(worst))
        log(f"  {S:5.1f}: " + " ".join(cells))
    if best:
        log(f"chosen: short notes +{best[0]:g} dB, long notes +{best[1]:g} dB (worst chip {100 * best[2]:.1f}%)")
    return best
