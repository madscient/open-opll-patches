# 再現の手順

この表（`data/`）の値を、自分のチップと台で確かめ、作り直すための手順です。道具ごとの使い方は [道具の使い方](../tools/README.md) にあります。

## 1. この手順でできること

- **確かめ**: 表の値をユーザー音色として鳴らし、同じチップの内蔵音色と波形を比べて、違いが残らないかを見ます（6 章）。この表の「状態」は、この確かめの結果です
- **推定**: 自分のチップの録音から値を推定し直します（5 章）。道具と順番は書いてありますが、**一続きに回して同じ表になるかは未検証です**

## 2. 必要なもの

| もの | この表で使ったもの | 条件 |
|---|---|---|
| チップ | YM2413B・YM2413-M・YMF281B-D・YMF281-D・YM2423B-X（1 個ずつ） | VRC7 は実チップを使っていません（模型で描いた） |
| 測定台 | RE1 のマザー（RE:birth MB1.3）と RE1-YM2413 のモジュール。ほかに SPFM Light の台、MGA に挿した MSX SOUND ENHANCER | FitomHwIF のプラグインで書き込みを送れるもの |
| クロック | 3.579545MHz | 音程の比で確かめます（3 章） |
| 録音機 | Roland DUO-CAPTURE（RE1）、CUBILUX HLMS-C4 のライン入力（MGA・SPFM Light）。RE1 の録音は、経路の途中で 44.1kHz を通っています | 48kHz・16 ビットで録れるライン入力 |
| PC | Windows 10、Python 3.13、numpy | [道具の使い方](../tools/README.md) |
| 模型 | NukedEngine（Nuked-OPLL）の DLL | VRC7 の描画と、推定の道具の比べる相手 |

**大きさの合わせ方:** 台の音量は、いちばん大きい音の山が −20〜−6dBFS に入り、無音を録ったときの山が −40dBFS より下になるように合わせます（3 章の 2・3 で出ます）。この表の録音では、音の山が RE1 で約 −20dBFS、MGA で約 −18dBFS、無音の山が RE1 で約 −45dBFS でした。録音機の側で音を加工する機能（自動の利得、雑音の除去）は切ります。

## 3. 台の確かめ

台を組んだり、チップや録音機を替えたりしたら、毎回この順で確かめます。

1. 取り込み口の番号を見る: `py harness/vgm2hw.py --list-devices`
2. 無音を録って床を見る: `py harness/vgm2hw.py --record quiet.wav --device DUO --record-only 3`。出てくる山（peak）が −40dBFS より下であれば通ります
3. 書き込みの時刻と音程を見る:
   ```
   py analysis/hwcheck.py make check.vgm
   py harness/vgm2hw.py check.vgm --port RE1:OPLL@1 --device DUO --record check.wav
   py analysis/hwcheck.py analyze check.wav
   ```
   音の頭が 9 個見つかり、キーオンの時刻のずれが 1ms 以内、音程の比が 1.0000x であれば通ります
4. チップの種類を見る: `py estimate/chipid.py --port RE1:OPLL@1 --device DUO --out id.wav`。
   「this is ym2413b」などと出ます。台の指定（`OPLL`・`OPLLP`・`OPLLX`）とチップは別物なので、ここで実物を確かめます。
   見分けるのは内蔵音色の値なので、値が同じ YM2413 と YM2413B はどちらも「ym2413b」と出ます。型番はチップの刻印で確かめます
5. 経路を測る: `py estimate/coupling.py --port RE1:OPLL@1 --device DUO --out c.wav --model-out m.wav --save estimate/board.json`。
   低域の落ち方（2 つの角の周波数）と、模型に対する録音の大きさの比が出て、`estimate/board.json` に書かれます。模型と録音を揃える道具は、このファイルを読みます
   （置き場は環境変数 `OPLL_BOARD` でも替えられます）。ファイルが無ければ、この表を作った台（RE1・DUO-CAPTURE）で測った値（45・50Hz、0.773）を使います

## 4. 録音の決まり

道具が作る曲は、次の決まりで鳴らします。自分で曲を作るときも合わせてください。

- F ナンバーは 290。ブロックは道具ごとに 0〜7 から選びます
- 1 音ごとに、前の音を速い解放の音（消すための音色）で底まで落としてから、次の音を鳴らします
- 比べる 2 音は、エンベロープの刻み（16384 標本、約 0.33 秒）の整数倍の間隔で鳴らし、刻みの中の位置を揃えます
- LFO の揺れを避けたい曲では、TEST（0Fh）の b1 を立てて LFO を止めます
- 録音は 48kHz・16 ビット・ステレオ。解析は左のチャンネルだけを使います
- 書き込みが 1.5ms 以上遅れた音は、比べに使いません（`voicefit.py`・`pairdiff.py`）

## 5. 推定

> **一続きでは未検証です。** この章の順番は、この表を作るときに使った道具を、結果を受け渡す順に並べたものです。空の値のファイルから始めて最後まで続けて回し、同じ表になるかは確かめていません。
> 5.2 の 1〜13 だけは（9 の `egrefine` を除いて）、模型の VRC7 で続けて回して最後まで動くことを確かめました（約 2 時間）。それだけでは表の値はそろわず、残りは 5.3 と 5.4 で決めます。

### 5.1 進め方

1. 空の値のファイルを作ります。形は `{"1": {"C.ML": 1, "M.TL": [25, 26], "M.AR": null, …}, …}` で、欄ごとに、決まった値・候補の並び・測れていない（`null`）のどれかを書きます。欄の名前は [データの説明](../data/README.md) にあります。
   `estimate/values/` のファイルはこの表の値なので、写して始めると推定になりません
2. 5.2 の道具で、録音から読める欄を読みます。読めない音色は 5.3 の道具で読み直します
3. 残った欄を、内蔵音色との波形の比べ（5.4）で選びます
4. 鳴らし通した音には出ない欄を、音の途中で音色番号を替えて読みます（5.7）
5. 6 章の確かめで違いが残ったら、5.4 に戻って欄を直し、録り直します

どの道具も、次の形で使います。

- **先に、答えの分かる音で確かめます。** 乱数で作ったユーザー音色を鳴らして当てる `truth`・`hwtruth` があります。外れが出る台では、その道具の結果は使えません
- **内蔵音色（`rom`）は 2 回録り、2 回とも同じ値になった欄だけを採ります**（模型は何度描いても同じ音なので 1 回で足ります）。この表の値には、1 回の録音で読んだ欄も混じっています
- **結果は、JSON と画面の出力を読んで、値のファイルに手で書きます。** 5.2 と 5.3 の結果をまとめて値のファイルに入れる道具はありません。`regimage.py apply` が書き戻せるのは、`voicefit.py` と `slcheck.py` の結果だけです
- 道具が「決まらない」と答えた欄は、空のまま次へ送ります

**台の使い分け:** この表では、5.2 と 5.3 を次の 2 つの台で回しました。RE1 の台では回していません（**未検証**）。RE1 は、5.4 の比べの一部、5.5、5.7、6 章に使いました。

| 台 | 使った段 | 理由 |
|---|---|---|
| SPFM Light | 下の表で「SPFM」の段 | 線スペクトルを 20kHz まで比べるので、高い音域の落ちない台が要る |
| MGA に挿した MSX SOUND ENHANCER（チップを載せ替えて使う） | 「MGA」の段 | 書き込みが予定の時刻から 0.1ms 以内に届く。ただし 10kHz で約 −3dB、20kHz で約 −7dB 落ちるので、線スペクトルの段には向かない |

### 5.2 録音から欄を読む

`P` は台とチップ（`--port`）、`N` は録音の取り込み口、`E` は模型の DLL、`D` は結果を置くフォルダです。2 回目は出力の名前を変えます。

| 順 | 決める欄 | 道具 | 先に要る結果 | 台 |
|---|---|---|---|---|
| 1 | キャリアとモジュレータの MULT、FB、DM、DC | `modfit.py rom` | − | SPFM |
| 2 | C.SL | `slfreeze.py rom` | − | SPFM・MGA |
| 3 | C.DR・C.KSR・C.SL と、持続の段で止まるか | `drfreeze.py rom` | − | SPFM・MGA |
| 4 | C.EGT・C.RR | `rrfit.py rom` | − | SPFM |
| 5 | C.AR（遅いもの）・C.KSR | `arfit.py rom` | 1 | SPFM |
| 6 | C.KSL | `kslswitch.py run` | − | SPFM |
| 7 | M.KSL | `modfit.py romksl` | 1 | SPFM |
| 8 | M.TL | `modfit.py romtl` | 1・7 | SPFM |
| 9 | M.DR・M.KSR・M.SL | `modfit.py romeg`、続けて `egrefine` | 1 | SPFM |
| 10 | AM・VIB（平らに続く音色） | `lfofit.py rom` | 1 | SPFM |
| 11 | AM・VIB（減衰する音色） | `lfofit.py romdecay` | 1 | SPFM |
| 12 | M.EGT・M.RR | `modrrfit.py rom` | 1 | SPFM |
| 13 | M.KSL・M.TL（減衰する音色） | `modksltl.py rom` | 7・12 | 録音なし |
| 14 | C.AR（速いもの） | `arfreeze.py truth` → `rom` → `fit` | − | MGA |
| 15 | C.DR・C.SL（速い減衰） | `drearly.py rom` | − | MGA |
| 16 | C.DR（15 で決まらない、もっと速いもの） | `drmatch.py rom` | 15 と、C.AR・C.SL・C.KSR・C.EGT・C.RR | 録音なし |

```
py estimate/modfit.py rom --engine E --port P --device N --out D/rom.wav --json D/rom.json
py estimate/slfreeze.py rom --engine E --port P --device N --out D/sl.wav --json D/sl.json
py estimate/drfreeze.py rom --engine E --port P --device N --out D/dr.wav --json D/dr.json
py estimate/rrfit.py rom --engine E --port P --device N --out D/rr.wav --json D/rr.json
py estimate/arfit.py rom --blocks 2,4,7 --rom-json D/rom.json --engine E --port P --device N --out D/ar.wav --json D/ar.json
py analysis/kslswitch.py run --patches 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --port P --device N --out-dir D/ksl --json D/ksl.json
py estimate/modfit.py romksl --rom-json D/rom.json --engine E --port P --device N --out D/mksl.wav --json D/mksl.json
py estimate/modfit.py romtl --rom-json D/rom.json --ksl-json D/mksl.json --engine E --port P --device N --out D/mtl.wav --json D/mtl.json
py estimate/modfit.py romeg --rom-json D/rom.json --engine E --port P --device N --out D/meg.wav --json D/meg.json
py estimate/modfit.py egrefine --json-in D/meg.json --keys 1,2,3 --rom-json D/rom.json --engine E --json D/meg2.json
py estimate/lfofit.py rom --rom-json D/rom.json --engine E --port P --device N --out D/lfo.wav --json D/lfo.json
py estimate/lfofit.py romdecay --patches 2,3,4 --rom-json D/rom.json --engine E --port P --device N --out D/lfod.wav --json D/lfod.json
py estimate/modrrfit.py rom --rom-json D/rom.json --engine E --port P --device N --out D/mrr.wav --json D/mrr.json
py estimate/modksltl.py rom --ksl-json D/mksl.json --curves D/mrr.json --json D/mksltl.json
py estimate/arfreeze.py truth --ars 9,10,11,12,13,14,15 --ksrs 0,1 --engine E --port P --device N --out D/art.wav --json D/art.json
py estimate/arfreeze.py rom --patches 2 --engine E --port P --device N --out D/arz2.wav --json D/arz2.json
py estimate/arfreeze.py fit --ref D/art.json --target D/arz2.json
py estimate/drearly.py rom --patches 2 --engine E --port P --device N --out D/dre2.wav --json D/dre2.json
py estimate/drmatch.py rom --engine E --known AR,SL,KSR,EGT,RR D/dre2.json
```

- 模型の VRC7 で 1〜13 を回したとき、いちばん長いのは 1 で、約 1 時間 25 分でした。ほかは 1 本 12 分以内です
- `--rom-json` には、2 回分の JSON をコンマで並べて渡せます。合った所だけを使います
- `--patches` を省くと 15 音色を回します（`lfofit.py romdecay` と 6・14 は、音色を書きます）。1 で組が決まらなかった音色は、1 の結果が要る段から外します
- 弱い所: `kslswitch.py` は、KSL が 0 でない音で正しく決まるかを確かめられていません（この表で 6 が決めた値は全部 0 です）。`romeg` は答えの分かる音で 1 個外れたので、候補の多い速い減衰は `egrefine` を通します。
  鳴らし通した音では同じになる組（SL が 0 の音と DR が 0 の音など）は、この節の道具では 1 つに決まりません。`hiddeneg.py` で決めます（5.7）

### 5.3 5.2 で読めない音色

持続の段に平らな所が無い音色、早く消える音色、キャリアが先に消える音色は、5.2 の多くの段が「決まらない」と答えます。鳴らし方を変えて読み直します。

| 読めない理由 | 鳴らし方 | 道具 | 決める欄 | 台 |
|---|---|---|---|---|
| 折れ目の無い 1 本の直線で下がり、減衰の段か持続の段か分からない | 途中で、段によって止まり方の変わる音に替える | `stageprobe.py rom` | C.DR・C.SL・C.EGT・C.RR | MGA |
| 早く消える、平らな所が無い | TEST（0Fh）の b0 で減衰・KSL・TL・AM を消し、平らな音にする | `b0fit.py rom` | MULT、FB、DM、DC | SPFM |
| モジュレータの段が分からない | 途中で、段によって止まり方の変わるモジュレータに替える | `modstage.py rom` | M.DR・M.SL・M.EGT・M.RR | SPFM |
| キーオンから鳴らすと、線がそろわないかモジュレータが黙る | 先に自分のユーザー音色で持続の段に置き、キーを押したまま内蔵音色の番号に替える | `modfit.py rom`・`romksl` の `--switch-in 0.1` | MULT、FB、DM、DC、M.KSL・M.TL、M.EGT・M.RR | SPFM |
| 同じ | 同じ | `switchread.py` の `lfo`・`lfodecay`・`ar`・`rr`・`rel`・`cksl`・`mdecay` | AM・VIB、C.AR、C.EGT・C.RR、C.KSL、M の減衰 | SPFM |

```
py estimate/stageprobe.py rom --lines 3:3:0,15:4:0 --engine E --port P --device N --out D/st.wav --json D/st.json
py estimate/b0fit.py grid --engine E
py estimate/b0fit.py rom --patches 2,14 --engine E --port P --device N --out D/b0.wav --json D/b0.json
py estimate/modstage.py rom --patches 3,10 --rom-json D/rom.json,D/b0.json --engine E --port P --device N --out D/ms.wav --json D/ms.json
py estimate/modfit.py romksl --switch-in 0.1 --primer-msl 4 --primer-csl 3 --patches 2,14 --rom-json D/rom.json,D/b0.json --engine E --port P --device N --out D/sw4.wav --json D/sw4.json
py estimate/switchread.py lfodecay --patches 2,14 --rom-json D/rom.json,D/b0.json --engine E --port P --device N --out D/lfosw.wav --json D/lfosw.json
```

- `stageprobe.py` の `--lines` は「音色:速さ:KSR」です。速さは 5.2 の 3 で読めた傾きから入れます
- `b0fit.py rom` の JSON は 5.2 の 1 と同じ形なので、`--rom-json` に並べて渡せます
- `--primer-msl`・`--primer-csl` は、替える前に置く深さ（SL）です。モジュレータの線が見えなければ浅く、キャリアだけを見たいときは 15 にします。`switchread.py` の `rr`・`rel`・`cksl` は、この録音を読み直すだけで、新しく録りません
- `switchread.py` は、5.2 で値の決まった音色を必ず一緒に回し、同じ値が出ることを見てから使います

### 5.4 残りを波形の比べで選ぶ

ここから先は、録音を読むのではなく、候補のユーザー音色と内蔵音色を同じ曲で鳴らし、波形の近いほうを選びます。この表では、モジュレータの AR の 60 欄のうち 48 欄（残りは 5.7）と、モジュレータの KSR・DR の半分あまりがここで決まりました。

1. **空いた欄を埋める:** 決まっていない欄を組ごとに振り、近い値に置き換えることを繰り返します。
   ```
   py estimate/voicefit.py fit --values V.json --patch 1 --port P --device N --out D/fit1 --json D/fit1.json
   py estimate/regimage.py apply V.json D/fit1.json
   ```
   空いた欄が多いまま始めると、別の組み合わせに落ち着くことがあります。`--start` で出発点を、`--range` で候補の幅を渡します
2. **確かめる:** `voicefit.py check`（6.1）
3. **合わないとき、外れた欄を探す:** `widescan.py` が、1 欄ずつ全部の値を試します。外れているのは、5.2 で決めた欄のこともあります
4. **頭だけが合わないとき:** `headprobe.py` が、立ち上がりで揃えて頭の数 ms を比べます。帰還が強く、頭が雑音になる音色は、`headhit.py` で多くの内蔵の音から同じ波形の相手を探します。候補が多ければ、先に `modelhead.py` で模型に描いて絞ります
5. **候補が数個残ったとき:** `race.py` が、欄ごとに、その欄が効く区間だけで比べます
6. **細かい違いを見る:** 対の比べ（6.2・6.3）で差が残ったら、`pairdiff.py solve`・`ties` で値を探し、替えた値で録り直します
7. **深い C.SL を決める:** C.SL が 13 以上か、13 以上の値と見分けられていない音色は、ここまでの比べでは 1 段の違いが見えません。段の大きさが音の頭より 30〜50dB 下で、録音の雑音に埋もれるためです。
   値のファイルの C.SL を候補の並び `[13, 14, 15]` にしてから、`slcheck.py` で決めます（12 も残っていれば 12 から並べ、`--sls 12,13,14,15` を付けます）
   ```
   py estimate/slcheck.py --values V.json --patch 11 --port P --device N --out D/sl11.wav --hold 1.0 --json D/sl11.json
   py estimate/regimage.py apply V.json D/sl11.json
   ```
   - 内蔵音色と、C.SL だけを 13・14・15 にした写しを同じ曲に並べます。離す直前のキャリアの線の大きさと、離してから消えるまでの時間を、音ごとの位相を揃えて平均して比べます
   - `--hold`（押す長さ）は、SL に着くまで取ります。この表では、YM2423 の 2 で 1.4 秒、11 で 1.0 秒、14 で 2.4 秒、YMF281 の 14 で 1.0 秒でした。足りなければ「still falling」と出て、決めずに止まります
   - 写しどうしを見分けられない録音でも、決めずに止まります。`--repeat` で音を増やします
   - 先に `--truth 14` で、答えの分かる音を当てられるかを見ます
8. **同じ音になる値をそろえる:** `samesound.py map` と `pairdiff.py ties` で、鳴らし通した音で同じに聞こえる値を出し、6.4 の規則で 1 つに決めます。残った値の違いは、5.7 で音の途中に音色を替えて読みます

### 5.5 リズム

BD は 2 つの演算子の FM、ほかの 4 音は 1 つの演算子の音なので、旋律とは別の道具で読みます。この表では RE1 の台で録りました。HH・CYM の MULT と、TOM の KSL は SPFM Light の台です。

| 音 | 欄 | 道具 |
|---|---|---|
| HH・SD・CYM・TOM | DR・SL・RR・EGT・KSR | `rhythmavg.py record` → `fit`（何十音も平均した大きさの移り方） |
| 同じ | AR | `rhythmrise.py record` → `read` |
| HH・CYM | AM・VIB | `rhythmphase.py record` → `read` |
| HH・CYM | MULT | `analysis/rhythmlines.py`（OPL2 の模型で描いた線の並びと比べる） |
| TOM | MULT | 録音の高さ（基本の 5 倍） |
| TOM | KSL | `rhythmksl.py run`。ほかの音は、`rhythmavg.py` の録音の、ブロックごとの大きさ |
| BD | C.DR・C.SL | `rhythmavg.py` |
| BD | ほかの全部 | `headfit.py` の `table`・`grid`・`search` で模型と比べ、`bdhit.py` で実チップのユーザー音色と比べる |

SD のように DR と SL が音に出ない組は、6.4 の規則で 0 にします。

### 5.6 この表では、どこまでどの道具で決まったか

4 チップ × 15 音色 × 24 欄 = 1440 欄の、今の値を決めた道具のまとまりです。2 つのまとまりを合わせて決めた欄は、後のまとまりに数えています。

| まとまり | YM2413B | YMF281 | YM2423 | VRC7（模型） | 計 |
|---|---|---|---|---|---|
| 5.2 録音から読む | 238 | 210 | 207 | 150 | 805 |
| 5.3 読めない音色 | 36 | 84 | 100 | 125 | 345 |
| 5.4 波形の比べ | 42 | 48 | 36 | 57 | 183 |
| 5.7 途中で替えて読む | 16 | 18 | 17 | 28 | 79 |
| この章に無い道具 | 28 | 0 | 0 | 0 | 28 |

- 5.7 の欄のうち、VRC7 の 1・4・7・8 番のキャリアの EGT・RR の 8 欄は、6.4 の「離してから減り始めるのが 1 標本だけ違う」組を、模型の描画で見分けて決めたものです
- 「この章に無い道具」の 28 欄は、YM2413B のキャリアの KSR・DR・SL・EGT・RR と、13 番の AM・VIB です。ほかの 3 チップでは、同じ欄を 5.2〜5.4 と 5.7 の道具で決めています。YM2413B でも、この章の道具だけで 28 欄が全部読めるかは確かめていません（**未検証**）。
  値は、ほかの欄と同じく 6 章の check に合格しています

### 5.7 鳴らし通した音には出ない欄を、途中で替えて読む

SL が 0 の音色の DR、DR が 0 の音色の SL、キャリアより早く立ち上がるモジュレータの AR などは、キーオンから鳴らし通した音にはほとんど出ません。音が鳴っている間に音色番号を替えると出ます。
エンベロープは、音色を替えても段と深さが続き、速さと SL だけが新しい音色のものになるからです。
`hiddeneg.py` は、自分のユーザー音色で決まった段と深さに置いた音を内蔵音色に替え、決まった時間の後に、深さを止めて読むユーザー音色に替えます。

| 決める欄 | 置いておく所 | 形 | 答えの分かる音で、答えが候補に入った数 |
|---|---|---|---|
| DR・KSR、SL の範囲 | 0dB と、SL より深い減衰の途中 | `rom` をブロック 2・4・6 で録り、`join` で合わせる | 実チップ 36 / 36 |
| 速い DR（`join` が「8..15」と出すもの） | 同じ | `fast`、12 以上は `edge` | `fast` は模型 30 / 30、`edge` は模型 24 / 24・実チップ 8 / 8 |
| DR が 0 の演算子の SL | いろいろな深さの減衰の途中 | `sl` | 模型 7 / 7 |
| 深い SL（6 以上） | 同じ | `deep` | 模型 48 / 48、実チップ 12 / 12 |
| EGT・RR（持続の段の速さ） | 持続の段 | `hold` | 模型 72 / 72、実チップ 27 / 30 |
| モジュレータの AR・KSR | 上がる途中 | `attack` | 模型 52 / 52、実チップ 21 / 21 |

```
py estimate/hiddeneg.py rom --block 2 --values V.json --port P --device N --out D/h2.wav --json D/h2.json
py estimate/hiddeneg.py rom --block 4 --values V.json --port P --device N --out D/h4.wav --json D/h4.json
py estimate/hiddeneg.py rom --block 6 --values V.json --port P --device N --out D/h6.wav --json D/h6.json
py estimate/hiddeneg.py join --values V.json --takes D/h2.json,D/h4.json,D/h6.json
py estimate/hiddeneg.py fast --patches 14M,5C --port P --device N --out D/hf.wav
py estimate/hiddeneg.py edge --patches 1M,15M --port P --device N --out D/hq.wav
py estimate/hiddeneg.py sl --patches 9M --port P --device N --out D/hs.wav
py estimate/hiddeneg.py deep --patches 13C,11M --values V.json --port P --device N --out D/hd.wav --json D/hd.json
py estimate/hiddeneg.py hold --patches 1C,1M,2C,2M --values V.json --port P --device N --out D/hh.wav --json D/hh.json
py estimate/hiddeneg.py attack --patches 5M,8M --values V.json --port P --device N --out D/ha.wav --json D/ha.json
```

- `5C` は 5 番のキャリア、`14M` は 14 番のモジュレータです。自分の台では、先に `truth` と、`attack`・`edge`・`hold`・`deep` の `--truths` で、答えの分かる音が当たるかを見ます
- **この段は最後に回します。** 5.4 の道具は鳴らし通した音だけを見るので、後から走らせると、ここで決めた AR と KSR が、鳴らし通した音で同じ値の中の小さい方に戻ることがあります
- KSR は AR と DR の両方の速さに効きます。DR の読みで KSR が変わったら、AR を `attack` で読み直します
- 値は、5.4 の結果と、この節の読みの全部に合う (AR, DR, KSR, SL, EGT, RR) の組から、6.4 の規則で 1 つ選びます。値のファイルには手で書きます
- 弱い所: `hold` は、実チップの RR 8 以上で KSR 1 の答えを 3 つ外しました。`rom` の「8..15」は候補の幅で、答えではありません。DR 15 では、KSR が 0 か 1 かは分かりません（速さが頭打ちになるため）
- 決めた値は、途中で音色を替えた対（6.2）で確かめます

## 6. 確かめ（評価）

### 6.1 check（波形の比べ）

```
py estimate/voicefit.py check --values estimate/values/ym2413b.json --patch 1 --port RE1:OPLL@1 --device DUO --out c1.wav --blocks 2,4 --hold 1.0 --json c1.json
```

- 条件: ブロック 2・4、押す長さ 1.0 秒、推定した値の写しを 3 回、内蔵音色を 8 回（既定）
- 点: 同じ録音の中で内蔵音色どうしが揺れる大きさ（限界）を 0 として、ユーザー音色がどれだけ離れているか（dB）。区間ごとに出し、平均します
- 判定: +1.5dB 以下なら合格（模型の描画は +6.0dB 以下）。この線は経験的に決めたもので、統計から導いた値ではありません
- 見分けられない欄: check は、1 欄だけ 1 段ずらした音色も一緒に鳴らし、見分けられなかった欄を画面の「one-step changes that sound the same」に出します。合格しても、その欄の値は check では確かめられていません。
  この表の実チップ 3 種では、ずらした 1,293 通りのうち 316（約 4 分の 1）が見分けられませんでした。多かったのは、モジュレータの AR・EGT と、キャリアの RR・DR・AR です。
  合格した音色でも、正しい値が見分けられなかった 1 段隣にあったことがあります（7 章の「深い C.SL を直した 4 音色」）
- 限界は録音ごとに出し直すので、判定の線は台が変わっても使えます。点の数字そのものは、台の間で直接比べないでください（限界の深さが台で違います。この表では、ブロック 2 の中ほどの区間で RE1 が約 −21dB、MGA が約 −36dB）。台の間で比べるのは、合否と、外れる音色・高さです
- 結果を値のファイルに入れる: `py estimate/regimage.py apply estimate/values/ym2413b.json c1.json`

check で確かめられるのは、限界（RE1 で約 −20dB）より大きな違いが無いことまでです。もっと細かい違いは 6.2 で見ます。

### 6.2 対の比べ（細かい違い）

内蔵音色と、推定した値のユーザー音色を、1 対ずつ続けて鳴らして引き算し、対を平均します。同じ台・同じチップの 2 音を引くので、台の癖が消え、雑音の床が −37〜−45dB まで下がります。

```
py estimate/pairdiff.py record --values V.json --patch 1,2,3 --port P --device N --out S_1.wav
py estimate/pairdiff.py record --values V.json --patch 1,2,3 --port P --device N --out L_1.wav --length L --pairs 4 --blocks 1,3,5,7
py estimate/pairdiff.py now --values V.json --patch 1,2,3 --rec S_1.wav
```

- 条件: 短い音（押す長さ 0.18 秒）10 対・ブロック 0〜7、長い音（1.6 秒）4 対・ブロック 1・3・5・7。対のどちらを先に鳴らすかは半分ずつです
- 区間: 短い音は 0〜2〜6〜20〜60〜180〜200〜240ms、長い音は 0〜0.1〜0.4〜0.8〜1.2〜1.6〜1.65〜1.8 秒
- 判定: 高さ × 区間ごとに、差の大きさが雑音（雑音が −35dB より小さければ −35dB）を、**短い音で +10dB、長い音で +7.5dB** 越えた所が 1 つでもあれば「差が残る」
- 「差が残らない」の意味: 約 −25dB（短い音）・−27.5dB（長い音）より大きい差が無いということです。同じ音だという意味ではありません。頭の雑音が大きい所では、これより粗くなります
- 除くもの: 書き込みが 1.5ms 以上遅れた音。対の差が、ほかの対の中央値から 8 倍より大きく離れた対（揃え損ない）
- `now` が見るのは、鳴らし通した音だけです。DR・SL・AR の一部は、値が違っていてもここに出ません

**途中で音色を替えた対:** `--first 13@0.06` を付けると、2 音とも内蔵音色 13 で鳴らし始め、0.06 秒後に、内蔵の的の音色と、その値のユーザー音色に替えます。5.7 で決めた欄を確かめる対です。

```
py estimate/pairdiff.py record --values V.json --patch 7,8,10 --port P --device N --out F_1.wav --pairs 8 --blocks 2,4 --first 13@0.06
py estimate/pairdiff.py record --values V.json --patch 7,8,10 --port P --device N --out null_F_1.wav --pairs 8 --blocks 2,4 --first 13@0.06 --null
py estimate/specdiff.py --patch 7,8,10 --rec F_1.wav --null-rec null_F_1.wav
```

- 始めの音色と替える時刻は、読みたい演算子が、確かめたい段の途中にあるように選びます。この表では、YM2413B のキャリアの DR に `13@0.06`、モジュレータの DR に `10@0.25`、モジュレータの AR に `9@0.01` を使いました
- `specdiff.py` は、短い窓の振幅スペクトルの差が、対の揺れ（雑音）をどれだけ越えるかを出します。決まった判定の線はありません。同じ条件の内蔵音色どうし（`--null`）の数と比べます
- 模型（VRC7）では、`--null` の録音と付けない録音が同じ書き込みの時刻になるので、2 つの WAV を標本ごとに引けます。値が正しければ、差は 0 です

**判定の線の決め方:** 線は、偶然に「差が残る」と出る音色が 5% 以下になるように決めました。台や、対の数・高さの数を変えたら決め直します。

1. 2 音とも内蔵音色にした対を、全部の音色で録ります（`record --null`。短い音と長い音）
2. 対ごとの差の符号を無作為に入れ替えて、1 音色あたり 60 通りの偶然の標本を作ります（内蔵音色どうしなら、どちらを先に引いても同じ分布になるため）
3. 音色ごとに、短い音の 56 か所と長い音の 28 か所のどこかで線を越える率を出します。短い音の線（+8〜+12dB）と長い音の線（+6〜+10dB）の 0.5dB 刻みの組のうち、
   どのチップでも率が 5% 以下になる組の中で、2 つの線の和が最も小さいものを選びます（同じなら短い音の線が小さい方）

```
py estimate/pairdiff.py record --values V.json --patch 1,2,3 --port P --device N --out null_S_1.wav --null
py estimate/pairdiff.py record --values V.json --patch 1,2,3 --port P --device N --out null_L_1.wav --null --length L --pairs 4 --blocks 1,3,5,7
py estimate/pairdiff.py limit --values V.json --patch 1,...,15 --rec null_S_*.wav null_L_*.wav --out ym2413b_limit.json
py estimate/pairdiff.py limit --from ym2413b_limit.json ymf281_limit.json ym2423_limit.json
```

最後のコマンドが、組ごとの率の表と、選んだ組を出します。この表では、45 音色（3 チップ × 15）で、選んだ組（短い音 +10dB・長い音 +7.5dB）の偶然に越える音色の率は、最も悪いチップで 4.7%、全体で 3.6% でした（2 つの線を +6dB にすると全体で 20.2%）。

### 6.3 時間ごとの大きさの比

6.2 の録音を、模型を使わずに録音どうしで揃え、1〜30ms の窓ごとに、内蔵音色とユーザー音色の電力の比を対ごとに出します。波形が音ごとに変わる音色でも、エンベロープの違いを 0.01dB の細かさで見られます。

```
py estimate/pairdiff.py env --patch 1,...,15 --rec S_1.wav S_4.wav ... --null-rec null_S_1.wav null_S_4.wav ...
```

- 点: 窓ごとの比の平均を誤差で割った 2 乗の平均（χ²/n）を、音色ごとに出します。同じ音なら 1 前後です。数えるのは、キーオンから 2ms より後で、山の窓から −25dB より大きい窓です
- 判定: 内蔵音色どうしの対（`--null-rec`）のどの音色よりも大きい音色に印が付きます。印の付いた音色は、欄を替えたユーザー音色で録り直し、点が対照の範囲まで下がる値を探します
この表では、5 音色の外れ（YM2413B の 1・6・14、YM2423 の 1、YMF281 の 6）を、6.2 の録音を増やして（30 対、雑音の床 −40〜−45dB）読み直して見つけました。YM2413B の 1、YM2423 の 1、YMF281 の 6 はこの比べで、YM2413B の 6・14 は 6.2 の線より下で 2 回とも同じ所に出た差から見つけ、欄を替えて録り直して確かめました。


### 6.4 同じに聞こえる値と、表に載せる値

違う値でも同じ音になるものは、次の規則で 1 つに決めます。「同じ音」には、鳴らし通した音だけでなく、音の途中で音色番号を替えた音も入れます。

- いつも同じ音になる組（音で区別できない組）: MULT の 11・13・15 は 10・12・14 にする。モジュレータの EGT 1 は「EGT 0・RR 0」にする（模型の 1,600 音で同じ結果）
- 鳴らし通した音では同じになる組（SL が 0 の音の DR、DR・EGT・RR がすべて 0 の音の SL など）: 音の途中で音色番号を替えると違いが出る。5.7 の読みで決める。リズムは途中で替えた音を測っていないので、0 にする
- キャリアの「EGT 0・RR 0」と「EGT 1・RR 7」: 離してから減り始めるのが 1 標本だけ違う。模型では、同じ書き込みの時刻の内蔵音色と標本ごとに比べて決める（VRC7 の 1・4・7・8 は「EGT 1・RR 7」）。実チップでは見分けられないので「EGT 0・RR 0」にする
- 測った範囲で見分けられなかった値: 6.1〜6.3 の比べで区別できなかった値の中から、8 バイトを 00h から順に比べて最も小さくなるものを選ぶ
- 選んだ値以外も同じ音になる欄は、表に「同じに聞こえる値」として残す

## 7. 期待される結果

この表と同じ台・同じ手順で確かめると、次の結果になります。自分の台で確かめるときの目安にしてください。

**check（6.1）。RE1、統一の条件で:**

| チップ | 合格 | 備考 |
|---|---|---|
| YM2413B | 15 / 15 | |
| YMF281 | 14 / 15 | 15 が合わない（写し 3 回が +4.0・+9.5・+12.8dB）。4・6・8・11 は YMF281B-D、ほかは YMF281-D |
| YM2423 | 15 / 15 | |
| VRC7 | 15 / 15 | 模型の描画（判定の線は +6.0dB） |

- YMF281 の 13・14 は、下の「深い C.SL」と「途中で替えた音」の直しの前の値を YMF281B-D で測ったときは合いませんでした。今の値は YMF281-D で合格です。値を直したためか、個体が違うためかは分けていません（**未検証**）

**対の比べ（6.2）。** 差が残らなかった音色は、YM2413B 14 / 15、YMF281 14 / 15、YM2423 14 / 15 でした。

- これは、下の 5 音色と、その次の 4 音色と、途中で替えた音で決め直した 28 音色を直す前の値で測った数です
- 残った 3 つは、YM2413B の 11（長い音、+8.4dB）、YM2423 の 9（短い音、+10.4dB）、YMF281 の 14（長い音、+7.7dB）です。前の 2 つは、同じ値で録った別の録音では同じ所に差が出ませんでした。
  YMF281 の 14 は、同じ値の長い音を録り直していません。偶然に越える音色の見込みは 45 音色 × 3.6% ≈ 1.6 音色です

**その後に直した 5 音色。** 6.3 の比べと、6.2 の線より下で再現する差から見つけた外れです。欄を替えて録り直し、内蔵音色との差が雑音の床まで消える値に直しました。

| 音色 | 欄 | 前 → 後 |
|---|---|---|
| YM2413B の 1 | キャリアの DR | 9 → 8 |
| YM2413B の 6 | モジュレータの AR | 10 → 13 |
| YM2413B の 14 | モジュレータの AR | 11 → 12 |
| YM2423 の 1 | モジュレータの AR | 8 → 9 |
| YMF281 の 6 | モジュレータの DR | 9 → 10 |

- 直した 5 音色は、RE1 の統一の条件の check で全部合格（−0.5〜+0.2dB）でした。YM2413B の 6 のモジュレータは、下の読みで、さらに AR 14・KSR 1 に変わりました
- YM2413-M（MGA に挿した MSX SOUND ENHANCER）でも、YM2413B の check は 15 / 15 合格（−2.4〜+1.2dB）でした。下の 10 音色を途中で替えた音で決め直す前の値です
- **直す前の値も check には合格していました。** 細かい違いの根拠は、check ではなく、対の比べ（6.2・6.3）です
- 台ごとに限界を取り直すので、判定の線（+1.5dB）は台ごとに使えます。点の数字は RE1 と MGA で直接比べず、合否と、外れる音色・高さで比べてください

**深い C.SL を直した 4 音色。** 5.4 の 7 の比べ（`slcheck.py`）で、キャリアの SL を 1 段ずつ直しました。RE1 で、ブロック 6・7、8 音ずつです。

| 音色 | 前 → 後 | 距離 D（写しの SL 13 / 14 / 15。18.5 以下なら合う） | 段の大きさ（ブロック 7。内蔵 / 直す前の値 / 直した値、dBFS） |
|---|---|---|---|
| YM2423 の 2 | 15 → 14 | 3717 / **0.5** / 104 | −71.4 / −72.8 / −71.4 |
| YM2423 の 11 | 14 → 15 | 4204 / 581 / **3.4** | −72.7 / −71.4 / −72.7 |
| YM2423 の 14 | 13 → 14 | 1480 / **3.3** / 45 | −71.3 / −64.7 / −70.9 |
| YMF281 の 14 | 14 → 15 | 6332 / 123 / **0.8** | −73.0 / −71.8 / −72.9 |

- YMF281 の 14 は YMF281-D で録りました。この章のほかの YMF281 の結果は、個体を書いていなければ YMF281B-D のものです
- **YM2423 の 3 音色は、直す前の値も check に合格していました。** 直した値の点は、YM2423 の 2・11・14 が −0.6・−0.6・−0.5dB です。2 と 14 は、直す前の値の check の録音に入っていた「C.SL を 1 段ずらした音色」の点です
- YMF281 の 14 の、直した値の点は −0.8dB です（YMF281-D）

**途中で替えた音で決め直した 40 音色。** 5.7 の読みで、4 チップの 60 音色のうち 40 音色・80 欄の値が変わりました（DR 30・SL 16・AR 13・RR 11・KSR 6・EGT 4）。変わる前の値も、鳴らし通した音ではほとんど見分けがつきません。

| チップ | 変わった音色 | 途中で替えた音の比べ（6.2） |
|---|---|---|
| YM2413B | 1・3・5・6・7・8・10・11・14・15 | 変わる前の値では 10 音色とも差が見え、今の値では内蔵音色どうしの揺れの内 |
| YMF281 | 1・2・3・5・7・9・10・12・13・15 | 今の値では内蔵音色どうしの揺れの内。2・3・10・13 は、変わる前の値でも差が見えない |
| YM2423 | 1・3・5・8・9・10・11・13 | 今の値では内蔵音色どうしの揺れの内。11 は、変わる前の値でも差が見えない |
| VRC7（模型） | 1・4・5・6・7・8・9・10・11・13・14・15 | 15 音色 × 134 音の全部が、内蔵音色と標本まで同じ。変わる前の値では、10 音色の 199 音で違う |

- 差が見えない 5 音色（YMF281 の 2・3・10・13、YM2423 の 11）は、変わった欄がとても深い所か、音への出方の小さいモジュレータにあり、この比べでは新旧を見分けられません。値は 5.7 の読みだけで決めています
- 鳴らし通した音の対（6.2 の短い音）では、実チップの 28 音色とも、今の値で差が残りませんでした。1 回だけ線を越えた YMF281 の 7 は、録り直すと消えました。C.SL などの深い欄が変わった 7 音色は長い音の対も録り、1 回だけ線を越えた YMF281 の 15 は、録り直すと消えました
- YMF281 は YMF281-D で録りました

## 8. 合わないときの切り分け

| 見えること | まず見るもの |
|---|---|
| どの音色も合わない | 3 章の確かめ。チップの種類（`chipid.py`）、書き込みの遅れ（`hwcheck.py`）、録音の床と山 |
| 頭の数 ms だけ合わない | 書き込みの遅れ（`.late.json`）。台の書き込みが数 ms 揺れると、頭の速い音色ほど外れます |
| ある台でだけ合わない | `recheck.py` で、前の台で決めた値を今の台で短く確かめ直す。経路の測り直し（`coupling.py`） |
| 対の比べで、偶然と思えない差が出る | 内蔵音色どうしの対（`--null`）を同じ条件で録り、同じ所に差が出ないかを見る |
| 対の比べで、ある高さだけ大きな差が出る | その高さで、対の順が偏っていないか（半分ずつになっているか） |
| 鳴らし通すと合うのに、途中で音色番号を替えると合わない | 5.7 の読み。鳴らし通した音では見えない DR・SL・AR が外れています |

## 9. 既知の限界

- **台の癖:** RE1 の台で録ると、内蔵音色の音にだけ、キーオンで小さな段差（1 音の山の約 1〜2%、時定数 8.5ms）が乗ります。チップの性質ではありません（SPFM Light と MGA では出ません）。`pairdiff.py` は、この段差を引いてから数えます
- **MGA の録音の頭のずれ:** MGA で録ると、曲に対する録音の頭のずれが回ごとに 0.55〜0.69 秒と変わります。`pairdiff.py` と `voicefit.py` は広く探しますが、ほかの道具は狭い範囲しか探さないものがあります
- **推定の再現:** 5 章の手順を、空の値から最後まで続けて回したことはありません。確かめは、3 章と、6.1・6.2 の録音と読み取り（途中で音色を替えた対を除く）を、YM2413B で書いたとおりに回して結果が出ることを確かめています
- **個体:** YM2413B の値は、YM2413B と YM2413-M の 1 個ずつで確かめました。ただし、5.7 の読みと、それで決め直した値の確かめは YM2413B だけです。YMF281 の 7 章の結果は YMF281B-D のもので、YMF281-D で録ったものはその場所に書いています。推定に使った YMF281 の録音には、2 個のどちらで録ったかを区別していないものがあります。YM2423 は 1 個（YM2423B-X）だけです
- **途中で替えた音:** 音の途中の替え方は、5.7 と 6.2 に書いた形だけを確かめています。リズムの音色は測っていません
- **VRC7:** 実チップを測っていません。模型（Nuked-OPLL）の描画から推定しています
- **細かさ:** 「同じに聞こえる値」は、測った細かさ（−25〜−45dB）の中で区別できなかったという意味です。もっと細かく測れば区別できる可能性があります
- **YMF281 の 15:** check に合っていません（+9.5dB）。対の比べ（6.2）では、短い音・長い音・途中で替えた音とも、録り直しても残る差はありませんでした。check に合わない理由は分かっていません
- **深い C.SL:** YM2423 の 2・11・14 と YMF281 の 14 は、5.4 の 7 と 5.7 の 2 つの形で読み、同じ値になりました。YMF281 の 2・3・10・13・15、YM2423 の 13、VRC7 の 6・14 のキャリアと、YMF281 の 10、YM2423 の 11・13、VRC7 の 6 のモジュレータの SL は、5.7 の形だけで決めています
