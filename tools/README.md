# 道具の使い方

内蔵音色を推定し、推定した値を確かめるための道具です。どれも Python のスクリプトで、コマンドラインから使います。
録音から表を作る順番は [再現の手順](../doc/procedure.md) にあります。ここには、道具ごとの目的、入力と出力、実行例を書きます。

## 動く環境

| もの | 版 | 入手先・備考 |
|---|---|---|
| Windows | 10 | 録音に waveIn（winmm）を使うため。ほかの OS では録音の部分が動きません |
| Python | 3.13 | 起動は `py`（Python ランチャー）で書いています |
| numpy | 2.5 | 道具が使う外部のライブラリはこれだけです |
| NukedEngine | `09fe0bc` | https://github.com/madscient/NukedEngine 。Nuked-OPLL を DLL（`NukedEngineApi.dll`）にしたもの。模型（エミュレータ）の描画に使います |
| FitomHwIF | `1e25e71` 以降 | https://github.com/madscient/FitomHwIF （MIT）。実チップを鳴らすプラグイン（`fitom_hw.dll`）。測定台（RE1・SPFM Light・MGA）に書き込みを送ります。組み方は向こうの README にあります（CMake・vcpkg、RE1 には FTDI の D2XX） |

FitomHwIF は `1e25e71` で RE1 の書き込みの時刻の揺れを減らしています。それより前の版では、RE1 で書き込みが数 ms 揺れ、頭の速い音色の比べが悪くなります。
プラグインの隣にある定義のファイル（`rebirth_modules.json`・`msxgca_cartridges.json`・`chip_waits.json`）も一緒に使います。

NukedEngine は Nuked-OPLL（GPL-2.0）を含みます。この道具は DLL を実行時に読み込むだけで、ソースは含みません。

置き場所の既定は、このリポジトリと同じ階層です。

```
../NukedEngine/build/bin/Release/NukedEngineApi.dll    模型の DLL（--engine で替えられます）
../FitomHwIF/build/Release/fitom_hw.dll                実チップのプラグイン（環境変数 FITOM_HW_PLUGIN で替えられます）
```

## 動作の確かめ

```
py -m unittest discover -s tests -v
```

155 本で、1〜2 分で終わります。道具の説明が、公開しない文書を指していないことも試験で確かめます（`tests/test_norefs.py`）。実チップは使いません。模型の DLL が無いと、一部の試験は飛ばします（skip と出ます）。

## 道具の地図

| 置き場 | 中身 |
|---|---|
| `harness/` | 鳴らす・録る。VGM の読み書き、実チップで鳴らして録る、模型で描く |
| `analysis/` | チップの性質を確かめる道具と、音色の 8 バイトとパラメータの行き来（`opllpatch.py`） |
| `estimate/` | 内蔵音色の値を推定する道具、推定した値を確かめる道具、表を作る道具。推定した値は `estimate/values/` |
| `tests/` | 試験 |

### 鳴らす・録る（`harness/`）

**`vgm2hw.py`** — VGM を実チップで鳴らし、同時に録音します。推定と確かめの道具は、中でこれを呼びます。

```
py harness/vgm2hw.py --list-devices
py harness/vgm2hw.py song.vgm --port RE1:OPLL@1 --device DUO --record out.wav
```

- 入力: VGM（YM2413 の書き込み）。出力: WAV（48kHz・16 ビット・ステレオ。解析は左のチャンネルだけを使います）
- `--port` で台とチップを選びます

| `--port` の形 | 意味 |
|---|---|
| `RE1:CHIP@SLOT` | RE1 のマザー（RE:birth MB1.3）のスロット SLOT のチップ。CHIP は `OPLL`（YM2413B）・`OPLLP`（YMF281）・`OPLLX`（YM2423） |
| `COMn:CHIP@SLOT` | SPFM Light の台（COM ポート n）のスロット SLOT |
| `MSXGCA:COMn` | MGA（MSXPLAYer Game Cartridge Adapter）に挿した MSX SOUND ENHANCER の OPLL（この表で使ったものは YM2413-M） |
| `MODEL:CHIP` | 実チップの代わりに模型で描く（`OPLL`・`VRC7` など）。`--device` は使いません |

- `--device` は録音の取り込み口の番号か名前の一部です（`--list-devices` で見ます）
- 書き込みが予定より 1ms 以上遅れたものは、録音の隣の `.late.json` に残ります。`voicefit.py`・`pairdiff.py` などは、1.5ms 以上遅れた音を比べに使いません

**`vgm2wav.py`** — VGM を模型で描いて WAV にします。

```
py harness/vgm2wav.py song.vgm out.wav --engine ../NukedEngine/build/bin/Release/NukedEngineApi.dll --chip OPLL
```

**`provenance.py`** — 使った DLL の出どころ（組んだ時刻と、そのリポジトリのコミット）を出します。

#### FitomHwIF で鳴らせない台

対応していません。推定と確かめの道具は、曲（VGM）を作ってすぐ `vgm2hw.py` で鳴らして録ります。曲だけを書き出して止まり、別の方法で録った WAV を後から読ませる機能はありません。
`--reuse-only` は、前に同じ曲を同じ `--port` で録った録音を読み直すためのものです。

### 台を確かめる

台を組んだら、推定の前にこの 3 つで確かめます（手順は [再現の手順](../doc/procedure.md) の 3）。

| 道具 | 目的 | 実行例 |
|---|---|---|
| `analysis/hwcheck.py` | 書き込みの時刻のずれ、音程、書き直しで音が乱れないか | `py analysis/hwcheck.py make check.vgm` → `vgm2hw.py` で録る → `py analysis/hwcheck.py analyze check.wav` |
| `estimate/chipid.py` | スロットに載っているチップの種類を、内蔵音色で見分ける | `py estimate/chipid.py --port RE1:OPLL@1 --device DUO --out id.wav` |
| `estimate/coupling.py` | 録音の経路の低域の落ち方と、模型に対する大きさの比 | `py estimate/coupling.py --port RE1:OPLL@1 --device DUO --out c.wav --model-out m.wav --save estimate/board.json` |

`coupling.py --save estimate/board.json` で測った値をファイルに書くと、模型と録音を揃える道具（`pairdiff.py`・`samesound.py`・`headfit.py` など）がそれを既定値として読みます。台が変わったら測り直します。

### 推定した値を確かめる

| 道具 | 目的 |
|---|---|
| `estimate/voicefit.py check` | 推定した値のユーザー音色と内蔵音色を同じ曲で鳴らし、波形を比べて合否を出す |
| `estimate/pairdiff.py record`・`now` | 内蔵音色とユーザー音色を対にして続けて鳴らし、引き算で細かい違いを見る |
| `estimate/recheck.py` | 台を替えたときに、前の台で決めた値が今の台でも合うかを短く確かめる |
| `estimate/slcheck.py` | 上の 2 つで見えない、深い C.SL（13〜15）を決める・確かめる |
| `estimate/specdiff.py` | 音の途中で音色を替えた対（`pairdiff.py record --first`）を、短い窓の振幅スペクトルで比べる |
| `estimate/pairturns.py` | 対の比べを、対照・今の値・候補で交互に何度か録り、点の幅を並べる |
| `estimate/samplediff.py` | 模型の VRC7 で、内蔵音色とユーザー音色を標本ごとに引いて、差の数を出す |

**`voicefit.py check`**

```
py estimate/voicefit.py check --values estimate/values/ym2413b.json --patch 1 --port RE1:OPLL@1 --device DUO --out c1.wav --blocks 2,4 --hold 1.0 --json c1.json
```

- 入力: 値のファイル、音色の番号。出力: 録音（`c1.wav`）、結果（`c1.json`）、画面に点と合否
- 推定した値と、その値から 1 欄だけ 1 段ずらした写しを、内蔵音色と混ぜて鳴らします。点は、内蔵音色どうしの揺れ（限界）からの差（dB）で、+1.5 以下を合格にします（模型は +6.0 以下）

**`pairdiff.py`**

```
py estimate/pairdiff.py record --values estimate/values/ym2413b.json --patch 1,2,3 --port RE1:OPLL@1 --device DUO --out S_1.wav
py estimate/pairdiff.py record --values estimate/values/ym2413b.json --patch 1,2,3 --port RE1:OPLL@1 --device DUO --out L_1.wav --length L --pairs 4 --blocks 1,3,5,7
py estimate/pairdiff.py now --values estimate/values/ym2413b.json --patch 1,2,3 --rec S_1.wav
```

- `record` は、内蔵音色とユーザー音色を、エンベロープの刻みの同じ位置で 1 対ずつ鳴らす曲を作って録ります。短い音（`S`、0.18 秒）は既定で 10 対・ブロック 0〜7 です
- ユーザー音色には、値のファイルの値をそのまま書きます
- `--null` を付けると、対の 2 音とも内蔵音色にします（偶然の差の大きさを測る対照）
- `--first 13@0.06` を付けると、2 音とも内蔵音色 13 で鳴らし始め、0.06 秒後に的の音色に替えます。読むのは `specdiff.py` と `env` だけです
- `now` は、高さ × 区間ごとの差の大きさと雑音を出し、「差が残る」所を数えます。判定の線は [再現の手順](../doc/procedure.md) の 6.2
- `solve`・`ties` は、残った差を模型の差と比べて値を探します
- 短い音と長い音の録音は、`now`・`ties` には一緒に渡せます。`solve`・`table` には、どちらか 1 つの長さだけを渡します
- `env` は、同じ録音を短い時間の窓ごとの大きさの比で読み、エンベロープの小さな違いを探します。`--null-rec` に内蔵音色どうしの録音を渡すと、その点と比べて印を付けます
- `limit` は、内蔵音色どうしの録音から、`now` の判定の線を選びます（チップごとに `--out` で書き、`--from` で合わせる）

```
py estimate/pairdiff.py env --patch 1,2,3 --rec S_1.wav --null-rec null_S_1.wav
py estimate/pairdiff.py limit --values estimate/values/ym2413b.json --patch 1,2,3 --rec null_S_1.wav null_L_1.wav --out ym2413b_limit.json
py estimate/pairdiff.py limit --from ym2413b_limit.json ymf281_limit.json ym2423_limit.json
```
- `solve`・`ties`・`table` は、録音の平均と模型の波形を、波形の相関とエンベロープの重なりの両方で揃えてから比べます（同じ波形が続く音で、1 周期ずれて揃わないように）

**`specdiff.py`**

```
py estimate/pairdiff.py record --values estimate/values/ym2413b.json --patch 7,8,10 --port RE1:OPLL@1 --device DUO --out F_1.wav --pairs 8 --blocks 2,4 --first 13@0.06
py estimate/pairdiff.py record --values estimate/values/ym2413b.json --patch 7,8,10 --port RE1:OPLL@1 --device DUO --out null_F_1.wav --pairs 8 --blocks 2,4 --first 13@0.06 --null
py estimate/specdiff.py --patch 7,8,10 --rec F_1.wav --null-rec null_F_1.wav
```

- 出力: 音色と高さごとに、差が雑音を越える量の平均と最大（dB）を、対の録音と内蔵音色どうしの録音で並べます。対の録音の数が、内蔵音色どうしの数と同じ程度なら、見分けがつきません
- `env`（大きさの比）では、モジュレータの違いはほとんど見えません。FM では、変調の深さが変わっても全体の電力が変わらないためです

**`pairturns.py`**

```
py estimate/pairturns.py estimate/values/ym2413b.json --dir turns --port RE1:OPLL@1 --device DUO "1:9@0.01:3:null;now;M.AR=12,M.KR=0" "11:S:2:null;now"
```

- 引数は「音色:対:回数:候補;候補;…」です。対は、`S`（短い音）・`L`（長い音）・`9@0.01`（始めの内蔵音色と、替えるまでの秒数）のどれか。候補は、`null`（2 音とも内蔵音色）・`now`（値のファイルの値）・`欄=値,欄=値`（その欄だけを替えた値）です
- 出力: 1 回ごとの点と、最後に候補ごとの点の幅。値のファイルは書き換えません
- 録音は `--dir` に残り、同じコマンドを回し直すと使い回します

**`samplediff.py`**

```
py estimate/samplediff.py estimate/values/vrc7.json --dir samples
py estimate/samplediff.py V.json --dir samples --patches 1 --try "now;C.SL=2;C.EG=1,C.RR=7"
```

- 短い音・長い音と、途中で替えた音 3 種を模型で描き、音ごとに、差の出た標本があるかを数えます。値が正しければ全部 0 です。模型でだけ使えます
- `--try` は、値のファイルの値の代わりに、欄を替えた候補を順に比べます。書き方は `pairturns.py` の候補と同じです。値のファイルは書き換えません

**`slcheck.py`**

```
py estimate/slcheck.py --values estimate/values/ym2423.json --patch 11 --port RE1:OPLLX@2 --device DUO --out sl11.wav --hold 1.0 --json sl11.json
py estimate/slcheck.py --values estimate/values/ym2423.json --patch 11 --port RE1:OPLLX@2 --device DUO --out sl11t.wav --hold 1.0 --truth 14
```

- 内蔵音色と、C.SL だけを 13・14・15 にした写しを同じ曲に並べ、キャリアの周波数の線だけを、音ごとの位相を揃えて平均して読みます。出力: 録音、画面に段の大きさ・消える時間・写しごとの距離と答え、`--json` で `regimage.py apply` の読む結果
- 答えを出すのは、合う写しが 1 つだけで、写しどうしも見分けられた録音だけです。決まらなければ理由を出し、終了コード 1 で終わります
- `--truth 14` は、内蔵音色の代わりに、C.SL を 14 にしたユーザー音色を的にします（道具の確かめ）

### 表を作る

**`estimate/regimage.py`**

```
py estimate/regimage.py dump estimate/values/ym2413b.json
py estimate/regimage.py readme README.md estimate/values/*.json
py estimate/regimage.py export data estimate/values/ym2413b.json estimate/values/ymf281.json estimate/values/ym2423.json estimate/values/vrc7.json estimate/values/rhythm.json
py estimate/regimage.py apply estimate/values/ym2413b.json c1.json
```

- `dump`・`readme`・`export` は、値のファイルの値をそのまま 8 バイトにします。MULT の 11・13・15 だけは 10・12・14 に揃えます
- `dump`: 8 バイトを画面に出します。`readme`: README の表を書き換えます（表は手で直しません）。`export`: チップごとの JSON を書きます（形は `data/README.md`）
- `apply`: `voicefit.py`（fit・check）と `slcheck.py` の結果の JSON を、値のファイルに書き戻します

**`estimate/voicefiles.py`** — エミュレータが読む音色ファイルを、`data/` の表から書き出します。

```
py estimate/voicefiles.py data voices
```

| 書き出すファイル | 使う所 | 中身 |
|---|---|---|
| `y8960_opll_voices.bin` | blueMSX+ の Y8960（OPLLEX） | 576 バイト。YM2413・YM2423・YMF281・VRC7 の順の 4 バンク |
| `mame-opll-instruments.zip` | MAME | チップごとに 144 バイトのファイルが 1 つ（`ym2413`・`ym2423`・`ymf281`・`ds1001`。`ds1001` は VRC7）と、使い方の説明 |

- 1 チップ分は 18 音色 × 8 バイトで、1〜15 番、BD、HH/SD、TOM/CYM の順です
- どちらも、実チップの録音（VRC7 はエミュレータの描画）から推定した値です。ROM のダンプではありません。MAME はダンプのチェックサムと違うという警告を出します
- VRC7 にはリズムが無いので、VRC7 の分のリズムの 3 組には、ほかの 3 チップで測った値を入れています
- blueMSX+ 用だけは、HH/SD の組の 01h に、HH の VIB と MULT を写しています。blueMSX+ のコアは、スネアの音程を SD の側の VIB と MULT から作るためです。`data/` の表では、この 2 つは音に使われない欄なので 0 です

### 推定する

内蔵音色のパラメータを、欄の種類ごとに別の道具で推定します。多くの道具は、答えの分かるユーザー音色（乱数で作った正解）で先に確かめる `truth`・`hwtruth` と、内蔵音色に当てる `rom` の形を持っています。

| 欄 | 道具 |
|---|---|
| MULT・FB・DM・DC・モジュレータの TL | `estimate/modfit.py`、`estimate/b0fit.py` |
| AM・VIB | `estimate/lfofit.py`、`estimate/switchread.py lfo`・`lfodecay` |
| キャリアの KSL | `analysis/kslswitch.py`、`estimate/switchread.py cksl` |
| キャリアの AR・KSR | `estimate/arfit.py`、`estimate/arfreeze.py`、`estimate/switchread.py ar` |
| キャリアの DR・SL | `estimate/drfit.py`、`estimate/drfreeze.py`、`estimate/drearly.py`・`estimate/drmatch.py`、`estimate/slfreeze.py`、`estimate/stageprobe.py`、深い SL は `estimate/slcheck.py` |
| キャリアの RR・EGT | `estimate/rrfit.py`、`estimate/switchread.py rr`・`rel` |
| モジュレータのエンベロープと KSL | `estimate/modfit.py romeg`・`romksl`、`estimate/modrrfit.py`、`estimate/modstage.py`、`estimate/modksltl.py`、`estimate/switchread.py mdecay` |
| 残りの欄を、内蔵音色との波形の比べで選ぶ | `estimate/voicefit.py fit`・`sweep`、`estimate/widescan.py`。続けて回すのは `estimate/fitloop.py` |
| 音の頭 | `analysis/headprobe.py`、`estimate/headhit.py`、`estimate/modelhead.py`、`estimate/headfit.py` |
| 残った候補を、欄ごとにその欄が効く区間で比べ直す | `estimate/race.py` |
| 同じに聞こえる値の組 | `estimate/samesound.py`、`estimate/pairdiff.py ties` |
| 鳴らし通した音には出ない DR・SL・AR・KSR・RR | `estimate/hiddeneg.py`（`all` で全部の読みを続けて回す） |
| 録音の読みを、値のファイル 1 つにまとめる | `estimate/assemble.py` |
| リズム | `analysis/rhythmavg.py`、`analysis/rhythmrise.py`、`analysis/rhythmphase.py`、`analysis/rhythmksl.py`、`analysis/rhythmlines.py`、`estimate/bdhit.py`、`estimate/headfit.py` |

使い方は、各ファイルの先頭の説明にあります。使う順番と台の使い分け、まとまりごとに決まった欄の数は [再現の手順](../doc/procedure.md) の 5 章にあります。

**`assemble.py`**

```
py estimate/assemble.py make V.json --takes D1,D2
py estimate/assemble.py check V.json --takes D1,D2
```

- 入力: 1 回の録音の結果（JSON）を置いたフォルダを、回の数だけ。ファイルの名前は、再現の手順の 5.2・5.3・5.7 のコマンドのとおりにします。出力: 値のファイル。決まった欄は値、いくつか残った欄は候補の並び、読めなかった欄は `null` です
- 2 回とも答えが出て、共通の値が残った読みだけを使います。模型の描画なら `--model` を付けて 1 回分で足ります
- 使わなかった読みと、食い違った読みは、画面に名前が出ます。すでにあるファイルには書きません
- `check` は、波形の比べで埋めた後の値が、`hiddeneg.py all` の読みに入っているかを見ます。入っていない欄があれば、名前を出して終了コード 1 で終わります

**`fitloop.py`**

```
py estimate/fitloop.py V.json --dir fit --patches 1,2,3 --port RE1:OPLL@1 --device DUO
py estimate/fitloop.py V.json --dir fit --patches 1,2,3 --port MODEL:VRC7 --device 0 --fit-repeat 1 --workers 3
```

- `voicefit.py` の `fit`・`check` と `widescan.py` を、合うまで続けて回します。**V.json を書き換える**ので、写しを渡します。`--workers` は、並べて回す音色の数です（模型だけ）
- 止まったら、同じコマンドで続きから回せます。終わっている回は、走らせずに結果を使い回します
- 値のファイルに候補の並びで入っていた値は、`--dir` に控えておきます。`widescan.py` で同じくらい良くなる値が並んだときに、先に採るためです
- `--rounds`（既定 5）回で合わなければ、いちばん近かった値を残して、その点を値のファイルの `check` に書きます

**`voicefit.py fit`** を 1 本だけ回すとき、曲が長くなりすぎる組は、内蔵でない方の音の繰り返し（`--repeat`、既定 3）を自動で減らします。減らした組と、1 回でも収まらずに飛ばした組は、画面に出ます。
