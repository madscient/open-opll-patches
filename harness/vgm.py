"""VGM の読み書き。このリポジトリで描くチップ（YM2413・YM3812）の書き込みと待ちだけを扱う。

VGM の待ちは 44100Hz の標本の数で数える。ヘッダーの位置とコマンドの長さは VGM の仕様による。
"""
import struct
import sys

VGM_RATE = 44100

# チップ → (書き込みのコマンド, ヘッダーのクロックの位置, クロックを読む最小の版)
CHIPS = {
    "YM2413": (0x51, 0x10, 0x100),
    "YM3812": (0x5A, 0x50, 0x151),
}
_CHIP_BY_COMMAND = {cmd: name for name, (cmd, _, _) in CHIPS.items()}

_HEADER_SIZE = 0x80
_VERSION = 0x151
_CLOCK_MASK = 0x3FFFFFFF  # b31・b30 はチップの変種と 2 個目の有無の印


class VgmError(ValueError):
    pass


class Vgm:
    """chip: 描くチップの名前（CHIPS の鍵）。events: (時刻, レジスタ, 値) の列。時刻は VGM の標本"""

    def __init__(self, chip, clock, events, total_samples):
        self.chip = chip
        self.clock = clock
        self.events = events
        self.total_samples = total_samples


class Writer:
    def __init__(self, chip, clock):
        if chip not in CHIPS:
            raise VgmError(f"unsupported chip: {chip}")
        self.chip = chip
        self.clock = clock
        self._command = CHIPS[chip][0]
        self._body = bytearray()
        self.time = 0

    def write(self, reg, value):
        self._body += bytes((self._command, reg & 0xFF, value & 0xFF))

    def wait(self, samples):
        if samples < 0:
            raise VgmError("negative wait")
        self.time += samples
        while samples > 0:
            n = min(samples, 0xFFFF)
            self._body += bytes((0x61,)) + struct.pack("<H", n)
            samples -= n

    def to_bytes(self):
        body = bytes(self._body) + b"\x66"
        header = bytearray(_HEADER_SIZE)
        header[0:4] = b"Vgm "
        struct.pack_into("<I", header, 0x04, _HEADER_SIZE + len(body) - 0x04)
        struct.pack_into("<I", header, 0x08, _VERSION)
        struct.pack_into("<I", header, 0x18, self.time)
        struct.pack_into("<I", header, 0x34, _HEADER_SIZE - 0x34)
        struct.pack_into("<I", header, CHIPS[self.chip][1], self.clock)
        return bytes(header) + body

    def save(self, path):
        with open(path, "wb") as f:
            f.write(self.to_bytes())


def _u32(data, pos):
    if pos + 4 > len(data):
        return 0
    return struct.unpack_from("<I", data, pos)[0]


def _skip_length(cmd):
    """読み飛ばすコマンドの、コマンドの後ろのバイト数。扱えないものは None"""
    if 0x30 <= cmd <= 0x3F or cmd in (0x4F, 0x50):
        return 1
    if 0x40 <= cmd <= 0x4E or 0x52 <= cmd <= 0x5F or 0xA0 <= cmd <= 0xBF:
        return 2
    if 0xC0 <= cmd <= 0xDF:
        return 3
    if 0xE0 <= cmd <= 0xFF:
        return 4
    return None


def read(data, chip=None):
    """VGM を読む。chip を省くと、クロックが入っているチップが 1 つだけのときにそれを選ぶ。

    描くチップ以外への書き込みと、2 個目のチップへの書き込みは数えて標準エラーに出し、捨てる。
    長さの分からないコマンド（0x68、0x90〜0x95 など）が来たら止める。
    """
    if data[0:4] != b"Vgm ":
        raise VgmError("not a VGM file")
    version = _u32(data, 0x08)
    data_start = 0x40 if version < 0x150 else 0x34 + _u32(data, 0x34)
    if data_start == 0x34:
        data_start = 0x40

    clocks = {}
    for name, (_, pos, min_version) in CHIPS.items():
        if version >= min_version and pos + 4 <= data_start:
            clock = _u32(data, pos) & _CLOCK_MASK
            if clock:
                clocks[name] = clock
    if chip is None:
        if len(clocks) != 1:
            raise VgmError(f"cannot choose a chip: clocks for {sorted(clocks)}")
        chip = next(iter(clocks))
    if chip not in clocks:
        raise VgmError(f"no clock for {chip} in the header")
    command = CHIPS[chip][0]
    second_command = command + 0x50

    events = []
    ignored = {}
    time = 0
    pos = data_start
    while True:
        if pos >= len(data):
            raise VgmError("missing end of sound data (0x66)")
        cmd = data[pos]
        pos += 1
        if cmd == command:
            events.append((time, data[pos], data[pos + 1]))
            pos += 2
        elif cmd == 0x61:
            time += data[pos] | (data[pos + 1] << 8)
            pos += 2
        elif cmd == 0x62:
            time += 735
        elif cmd == 0x63:
            time += 882
        elif 0x70 <= cmd <= 0x7F:
            time += (cmd & 0x0F) + 1
        elif 0x80 <= cmd <= 0x8F:
            time += cmd & 0x0F
            ignored[0x80] = ignored.get(0x80, 0) + 1
        elif cmd == 0x66:
            break
        elif cmd == 0x67:
            if data[pos] != 0x66:
                raise VgmError(f"broken data block at 0x{pos - 1:X}")
            size = _u32(data, pos + 2) & 0x7FFFFFFF
            pos += 6 + size
            ignored[0x67] = ignored.get(0x67, 0) + 1
        else:
            n = _skip_length(cmd)
            if n is None:
                raise VgmError(f"unsupported command 0x{cmd:02X} at 0x{pos - 1:X}")
            pos += n
            ignored[cmd] = ignored.get(cmd, 0) + 1
    if ignored:
        detail = ", ".join(f"0x{c:02X}: {n}" for c, n in sorted(ignored.items()))
        note = " (includes writes to a second chip)" if second_command in ignored else ""
        print(f"vgm: ignored {detail}{note}", file=sys.stderr)

    total = _u32(data, 0x18)
    return Vgm(chip, clocks[chip], events, max(total, time))


def load(path, chip=None):
    with open(path, "rb") as f:
        return read(f.read(), chip)
