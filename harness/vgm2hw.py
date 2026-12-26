"""VGM を FitomHwIF のプラグインで実チップに鳴らす（SPFM Light の台に挿したモジュール）。

    py harness/vgm2hw.py IN.vgm --port COMn [--module RE1-YM2413] [--chip OPLLP] [--light-slot 0]
        [--plugin PATH/fitom_hw.dll] [--lead 1.0] [--record OUT.wav --device SPEC [--tail 0.5]] [--dry-run]
    py harness/vgm2hw.py --list-devices
    py harness/vgm2hw.py --record OUT.wav --device SPEC --record-only SEC

--record を付けると、取り込み口（--device は番号か名前の一部）から 16 ビット・ステレオ・48kHz で録る。録音は台を開く前に
始め、鳴らし終えてから --tail 秒後に止める。--interface MSXGCA では、開いてから 0.3 秒後に始め、閉じる前に止める（MGA の
電源を入れ切りする音を入れない）。--record-only は、プラグインに触れずに SEC 秒だけ録る（取り込みの側の確かめ）。
台を開いてから --lead 秒待って鳴らし始める。台は開くたびにリセットされる。
--module・--chip・--light-slot は FMEngineTest の dev/hwtest/mkhw.py と同じ。--chip はモジュールに差し替えて載せた
チップ（rebirth_modules.json の alternatives）で、省くとモジュールの定義のチップ。--plugin を省くと、このリポジトリの隣の
FitomHwIF の Release の組み上がりを使う（環境変数 FITOM_HW_PLUGIN があればその場所。--port しか渡さない推定の道具から、写した DLL で測り続けるため。
FitomHwIF の側が DLL を組み直しても、測定の途中で DLL が変わらない）。モジュールの定義とチップの待ちの表は、プラグインの隣のものを使う。
--dry-run は、プラグインを読み込まずに、作るプロファイルと鳴らす書き込みの数だけを出す。
--port MSXGCA:COMn は --interface MSXGCA --port COMn と同じ（--port しか渡さない推定の道具から MGA を使うため）。
--port COMn:CHIP は --port COMn --chip CHIP と同じ（同じ理由で、SPFM の台に差し替えて載せたチップを選ぶ。例: COM7:OPLLP は YMF281）。
--port COMn:CHIP@1 は、それに --light-slot 1 を付けたのと同じ（台の 2 つのスロットに別のチップを載せたとき）。
--port RE1:CHIP@SLOT は、RE1 のマザー（RE1-MB00）のスロット SLOT（RE1-EXT400 の CN3 が 0）に載せた CHIP。COM の番号の代わりに、FT245R の
EEPROM のデスクリプション（--re1-description）で選ぶ。モジュールは CHIP を載せられるものを rebirth_modules.json から引く。RE1 は開いてもチップを
リセットしないので、開いた後に /IC を下げてから鳴らす（/IC はバスに共通なので、ほかのスロットのチップもリセットされる）。録音はその後に始める。
--port MODEL:CHIP は、実チップの代わりに FmEngineApi のエンジン（--engine。省くと隣の NukedEngine の Release）の CHIP で描き、--record の
WAV に書く（VRC7 は鳴らせる環境が無く、Nuked-OPLL の描画から推定する。--port しか渡さない推定の道具をそのまま回すため）。
--device は使わない。描く標本化周波数はチップの 3579545 / 72 Hz（エンジンの補間を通さない。modfit.RATE と同じ）。

書き込みの時刻はこちらで作る。プラグインの送り出しと USB を通るので、実チップに届く時刻は数 ms ずれる。
"""
import argparse
import array
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vgm  # noqa: E402

DEFAULT_PLUGIN = Path(os.environ.get("FITOM_HW_PLUGIN") or HERE.parent.parent / "FitomHwIF" / "build" / "Release" / "fitom_hw.dll")
# FMEngineTest の src/main.cpp の kPluginDrainMs と同じ。プラグインは書き込みを貯めてから送る
DRAIN = 0.1
OPEN_SETTLE = 0.3
MSXGCA_PREFIX = "MSXGCA:"
MODEL_PREFIX = "MODEL:"
RE1_PREFIX = "RE1:"
RE1_DESCRIPTION = "RE:birth MB1.3"
RE1_SLOTS = 16
DEFAULT_ENGINE = HERE.parent.parent / "NukedEngine" / "build" / "bin" / "Release" / "NukedEngineApi.dll"
MODEL_RATE = 3579545 // 72
MODULE_VGM_CHIP = {"OPLL": "YM2413", "OPLLX": "YM2413", "OPLL2": "YM2413", "OPLLP": "YM2413",
                   "OPL2": "YM3812", "OPL": "YM3812"}


def build_profile(modules, module, chip, light_slot, port):
    """rebirth_modules.json の中身から、SPFM Light の台のプロファイルを作る。(プロファイル, 鳴らすチップ, クロック)"""
    mod = next((m for m in modules["modules"] if m["name"] == module), None)
    if mod is None:
        raise ValueError(f"{module} is not in rebirth_modules.json")
    if len(mod["chips"]) != 1:
        raise ValueError(f"{module} has more than one chip")
    mc = mod["chips"][0]
    hw_chip = chip or mc["chip"]
    allowed = [mc["chip"]] + mc.get("alternatives", [])
    if hw_chip not in allowed:
        raise ValueError(f"{hw_chip} does not fit {module} ({', '.join(allowed)})")
    slot = {"slot": light_slot, "module": module}
    if hw_chip != mc["chip"]:
        slot["chip"] = hw_chip
    profile = {"interfaces": [{"type": "SPFM_LIGHT", "port": port, "slots": [slot]}]}
    return profile, hw_chip, mod["clock"] // mc.get("clock_divider", 1)


def build_re1_profile(modules, chip, slot, description):
    """RE1 のマザーのプロファイル。(プロファイル, モジュールの名前, 開くときの値)"""
    hits = [m for m in modules["modules"] if len(m["chips"]) == 1
            and chip in [m["chips"][0]["chip"]] + m["chips"][0].get("alternatives", [])]
    if len(hits) != 1:
        raise ValueError(f"{chip} fits {len(hits)} modules in rebirth_modules.json ({', '.join(m['name'] for m in hits)})")
    if not 0 <= slot < RE1_SLOTS:
        raise ValueError(f"RE1 slot {slot} is out of range")
    entry = {"slot": slot, "module": hits[0]["name"]}
    if chip != hits[0]["chips"][0]["chip"]:
        entry["chip"] = chip
    profile = {"interfaces": [{"type": "RE1", "description": description, "slots": [entry]}]}
    return profile, hits[0]["name"], {"type": "RE1", "slot": slot}


def build_msxgca_profile(port, cartridge, chip):
    """MGA（MSXPLAYer Game Cartridge Adapter）に挿したカートリッジのプロファイル。(プロファイル, 開くときの値)。カートリッジとチップの
    名前は、プラグインの隣の msxgca_cartridges.json の名前（MSE の OPLL はカートリッジ MSE、チップ MSE/OPLL）。port を必ず書く
    （省くとプラグインが MGA を探して電源を入れにいく）"""
    slot = {"slot": 0, "cartridge": cartridge, "chip": chip}
    profile = {"interfaces": [{"type": "MSXGCA", "port": port, "slots": [slot]}]}
    return profile, {"type": "MSXGCA", "port": port, "slot": 0}


def wait_until(deadline):
    while True:
        left = deadline - time.perf_counter()
        if left <= 0:
            return
        if left > 0.003:
            time.sleep(left - 0.002)


def record(path, device, seconds):
    from wavein import WaveIn, find_device

    rec = WaveIn(find_device(device))
    rec.start()
    time.sleep(seconds)
    pcm = rec.stop()
    rec.save(path, pcm)
    report_recording(path, pcm)


def report_recording(path, pcm, rate=48000, channels=2):
    samples = array.array("h", pcm)
    peak = max((abs(s) for s in samples), default=0)
    level = f"{20 * math.log10(peak / 32768):.1f} dBFS" if peak else "silent"
    print(f"vgm2hw: recorded {len(samples) / channels / rate:.2f} s to {path}, peak {level}", file=sys.stderr)


HIGH_PRIORITY_CLASS = 0x80


def set_priority(priority):
    """このプロセスの優先度を変え、前の値を返す。ほかのプログラムが CPU を使い切っていると、プラグインの書き込みの呼び出しが USB の完了を待ったまま
    数百 ms 起こされず、音の間隔が崩れる"""
    import ctypes
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.GetPriorityClass.argtypes = [ctypes.c_void_p]
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    before = k.GetPriorityClass(k.GetCurrentProcess())
    if not k.SetPriorityClass(k.GetCurrentProcess(), priority):
        print("vgm2hw: could not raise the process priority", file=sys.stderr)
    return before


def play(plugin_path, profile, open_params, song, lead, rec_path=None, device=None, tail=0.5, rec_while_open=False,
         reset=False, late_log=None):
    """rec_while_open: 録音を台を開いた後に始め、閉じる前に止める。MGA は HWPlugin_Init で電源を入れ、閉じるときに切り、
    そのたびに −12dBFS ほどの低い音が出て、音の頭の検出がそれを拾うため。reset: 開いた後にチップをリセットする（RE1）。
    late_log: 1ms を超えて遅れて呼んだ書き込みを [予定の秒, 遅れの ms] の並びで書く JSON"""
    from hwplugin import HwPlugin

    rec = None
    if rec_path:
        from wavein import WaveIn, find_device
        rec = WaveIn(find_device(device))
        if not rec_while_open:
            rec.start()
    timer = None
    if sys.platform == "win32":
        # Windows の既定のタイマーの刻み（約 15ms）では、こちらの待ちもプラグインの送り出しのスレッドも粗くなる
        import ctypes
        timer = ctypes.windll.winmm
        timer.timeBeginPeriod(1)
        priority = set_priority(HIGH_PRIORITY_CLASS)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            profile_path = Path(tmp) / "vgm2hw_profile.json"
            profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
            plugin = HwPlugin(plugin_path, profile_path)
            try:
                handle = plugin.open(open_params)
                try:
                    clock = plugin.clock(handle)
                    if clock != song.clock:
                        print(f"vgm2hw: the chip runs at {clock} Hz but the VGM says {song.clock} Hz", file=sys.stderr)
                    if reset:
                        plugin.reset(handle)
                    start = time.perf_counter() + lead
                    if rec is not None and rec_while_open:
                        # 電源を入れた音は Init の戻りの約 0.14 秒前に出て、戻る頃には −55dBFS ほどまで下がっている（1 回の測定）
                        wait_until(start - lead + min(OPEN_SETTLE, lead / 2))
                        rec.start()
                    late = []
                    blocked = []
                    for i, (t, reg, value) in enumerate(song.events):
                        deadline = start + t / vgm.VGM_RATE
                        wait_until(deadline)
                        called = time.perf_counter()
                        if called - deadline > 0.001:
                            late.append((i, t / vgm.VGM_RATE, called - deadline))
                        plugin.write(handle, reg, value)
                        # プラグインは送り出しの間も待ち行列の鍵を握るので、書き込みの呼び出しが止まることがある
                        spent = time.perf_counter() - called
                        if spent > 0.001:
                            blocked.append((i, t / vgm.VGM_RATE, spent))
                    wait_until(start + song.total_samples / vgm.VGM_RATE + DRAIN)
                    print(f"vgm2hw: {len(song.events)} writes; called more than 1 ms late: {len(late)}, "
                          f"call took more than 1 ms: {len(blocked)}", file=sys.stderr)
                    if late_log:
                        Path(late_log).write_text(json.dumps([[t, d * 1000] for _, t, d in late]), encoding="utf-8")
                    for label, rows in (("late", late), ("blocked", blocked)):
                        for i, t, d in sorted(rows, key=lambda r: -r[2])[:5]:
                            print(f"  {label}: write {i} at {t:.3f} s, {d * 1000:.2f} ms", file=sys.stderr)
                    if rec is not None and rec_while_open:
                        time.sleep(tail)
                        pcm = rec.stop()
                        rec.save(rec_path, pcm)
                        report_recording(rec_path, pcm)
                        rec = None
                finally:
                    plugin.close(handle)
            finally:
                plugin.shutdown()
        if rec is not None:
            time.sleep(tail)
    finally:
        if timer is not None:
            timer.timeEndPeriod(1)
            set_priority(priority)
        if rec is not None:
            pcm = rec.stop()
            rec.save(rec_path, pcm)
            report_recording(rec_path, pcm)


def main(argv=None):
    ap = argparse.ArgumentParser(description="VGM を FitomHwIF のプラグインで実チップに鳴らす")
    ap.add_argument("vgm", nargs="?")
    ap.add_argument("--port")
    ap.add_argument("--module", default="RE1-YM2413")
    ap.add_argument("--chip", default=None)
    ap.add_argument("--light-slot", type=int, default=0, choices=[0, 1])
    ap.add_argument("--interface", default="SPFM_LIGHT", choices=["SPFM_LIGHT", "MSXGCA"],
                    help="MSXGCA は MGA に挿したカートリッジ（--cartridge・--cart-chip。--module・--chip・--light-slot は使わない）")
    ap.add_argument("--cartridge", default="MSE")
    ap.add_argument("--cart-chip", default="MSE/OPLL")
    ap.add_argument("--plugin", default=str(DEFAULT_PLUGIN))
    ap.add_argument("--lead", type=float, default=1.0)
    ap.add_argument("--record", help="録音を書く WAV")
    ap.add_argument("--device", help="取り込み口の番号か、名前の一部")
    ap.add_argument("--tail", type=float, default=0.5, help="鳴らし終えてから録る秒数")
    ap.add_argument("--record-only", type=float, default=0.0, help="プラグインに触れずに録る秒数")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--late-log", help="遅れて呼んだ書き込みの一覧を書く JSON")
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE), help="--port MODEL:CHIP で描くエンジンの DLL")
    ap.add_argument("--re1-description", default=RE1_DESCRIPTION, help="--port RE1:CHIP@SLOT のマザーの EEPROM のデスクリプション（完全一致）")
    args = ap.parse_args(argv)

    if args.list_devices:
        from wavein import devices
        for i, name in enumerate(devices()):
            print(i, name)
        return 0
    if args.record and not args.device:
        ap.error("--record needs --device")
    if args.record_only:
        if not args.record:
            ap.error("--record-only needs --record")
        record(args.record, args.device, args.record_only)
        return 0
    if not args.vgm or not args.port:
        ap.error("the VGM and --port are required")
    if args.port.upper().startswith(MODEL_PREFIX):
        if not args.record:
            ap.error("--port MODEL:CHIP needs --record")
        import provenance
        import vgm2wav
        chip = args.port[len(MODEL_PREFIX):]
        song = vgm.load(args.vgm, vgm2wav.ENGINE_TO_VGM[chip])
        print(f"vgm2hw: model {chip}, {provenance.describe(args.engine)}", file=sys.stderr)
        rate, left, right = vgm2wav.render(song, args.engine, chip, MODEL_RATE, tail=args.tail)
        vgm2wav.write_wav(args.record, rate, left, right)
        print(f"vgm2hw: rendered {len(left) / rate:.2f} s to {args.record}", file=sys.stderr)
        return 0
    # 推定の道具は --port だけを渡すので、台の種類は port の接頭辞で、SPFM の台に差し替えて載せたチップは port の後ろの :チップ名 で選べる
    re1 = args.port.upper().startswith(RE1_PREFIX)
    if re1:
        chip, at, slot = args.port[len(RE1_PREFIX):].partition("@")
        if not at or not slot.isdigit():
            ap.error("--port RE1:CHIP@SLOT needs the slot number")
        re1_chip, re1_slot = chip, int(slot)
    elif args.port.upper().startswith(MSXGCA_PREFIX):
        args.interface = "MSXGCA"
        args.port = args.port[len(MSXGCA_PREFIX):]
    elif ":" in args.port:
        args.port, chip = args.port.split(":", 1)
        if "@" in chip:
            chip, slot = chip.split("@", 1)
            if slot not in ("0", "1"):
                ap.error(f"--port ...@{slot}: the SPFM Light slot is 0 or 1")
            args.light_slot = int(slot)
        if args.chip and args.chip != chip:
            ap.error(f"--chip {args.chip} and --port ...:{chip} disagree")
        args.chip = chip

    plugin_path = Path(args.plugin)
    if re1:
        modules = json.loads((plugin_path.parent / "rebirth_modules.json").read_text(encoding="utf-8"))
        profile, module, open_params = build_re1_profile(modules, re1_chip, re1_slot, args.re1_description)
        song = vgm.load(args.vgm, MODULE_VGM_CHIP[re1_chip])
        where = f"RE1 {module} slot {re1_slot} chip {re1_chip}"
    elif args.interface == "MSXGCA":
        profile, open_params = build_msxgca_profile(args.port, args.cartridge, args.cart_chip)
        song = vgm.load(args.vgm, "YM2413")
        where = f"MSXGCA {args.cartridge} chip {args.cart_chip}"
    else:
        modules = json.loads((plugin_path.parent / "rebirth_modules.json").read_text(encoding="utf-8"))
        profile, hw_chip, _ = build_profile(modules, args.module, args.chip, args.light_slot, args.port)
        open_params = {"type": "SPFM_LIGHT", "slot": args.light_slot}
        song = vgm.load(args.vgm, MODULE_VGM_CHIP[hw_chip])
        where = f"{args.module} slot {args.light_slot} chip {hw_chip}"
    print(f"vgm2hw: {where}, {len(song.events)} writes, {song.total_samples / vgm.VGM_RATE:.2f} s, plugin {plugin_path.resolve()}", file=sys.stderr)
    if args.dry_run:
        print(json.dumps(profile, indent=2))
        return 0
    play(plugin_path, profile, open_params, song, args.lead, args.record, args.device, args.tail,
         rec_while_open=re1 or args.interface == "MSXGCA", reset=re1, late_log=args.late_log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
