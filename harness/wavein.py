"""Windows の waveIn（winmm）で取り込み口から 16 ビット PCM を録る。

形は openMSX_Y8960 の doc/fork/y8960/level/tones-mga.ps1 の録音の部分と同じ。0.1 秒の箱を 8 つ、ドライバーが
非同期に埋めるので、別のスレッドが埋まった印（WHDR_DONE）を 5ms ごとに見て、取り出して積み直す。
"""
import ctypes
import struct
import threading
import time
from ctypes import wintypes

WHDR_DONE = 0x1
_COUNT = 8


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [("wFormatTag", wintypes.WORD), ("nChannels", wintypes.WORD), ("nSamplesPerSec", wintypes.DWORD),
                ("nAvgBytesPerSec", wintypes.DWORD), ("nBlockAlign", wintypes.WORD),
                ("wBitsPerSample", wintypes.WORD), ("cbSize", wintypes.WORD)]


class WAVEHDR(ctypes.Structure):
    _fields_ = [("lpData", ctypes.c_void_p), ("dwBufferLength", wintypes.DWORD), ("dwBytesRecorded", wintypes.DWORD),
                ("dwUser", ctypes.c_size_t), ("dwFlags", wintypes.DWORD), ("dwLoops", wintypes.DWORD),
                ("lpNext", ctypes.c_void_p), ("reserved", ctypes.c_size_t)]


class WAVEINCAPSW(ctypes.Structure):
    _fields_ = [("wMid", wintypes.WORD), ("wPid", wintypes.WORD), ("vDriverVersion", wintypes.UINT),
                ("szPname", wintypes.WCHAR * 32), ("dwFormats", wintypes.DWORD), ("wChannels", wintypes.WORD),
                ("wReserved1", wintypes.WORD)]


def _winmm():
    return ctypes.windll.winmm


def _check(result, what):
    if result != 0:
        raise OSError(f"waveIn {what} failed: MMRESULT {result}")


def devices():
    mm = _winmm()
    names = []
    for i in range(mm.waveInGetNumDevs()):
        caps = WAVEINCAPSW()
        mm.waveInGetDevCapsW(ctypes.c_size_t(i), ctypes.byref(caps), ctypes.sizeof(caps))
        names.append(caps.szPname)
    return names


def find_device(spec):
    """番号か、名前の一部で取り込み口を選ぶ。名前に当たるものが 1 つでないときは止める"""
    names = devices()
    if spec.isdigit():
        index = int(spec)
        if index >= len(names):
            raise ValueError(f"no capture device {index}: {names}")
        return index
    hits = [i for i, n in enumerate(names) if spec.lower() in n.lower()]
    if len(hits) != 1:
        raise ValueError(f"capture device '{spec}' matches {len(hits)} of {names}")
    return hits[0]


class WaveIn:
    def __init__(self, device, rate=48000, channels=2):
        self.rate, self.channels = rate, channels
        self._mm = _winmm()
        fmt = WAVEFORMATEX(1, channels, rate, rate * channels * 2, channels * 2, 16, 0)
        self._handle = ctypes.c_void_p()
        _check(self._mm.waveInOpen(ctypes.byref(self._handle), device, ctypes.byref(fmt), 0, 0, 0), "open")
        self._buf_len = rate // 10 * channels * 2
        self._bufs = [ctypes.create_string_buffer(self._buf_len) for _ in range(_COUNT)]
        self._hdrs = [WAVEHDR() for _ in range(_COUNT)]
        self._queued = [False] * _COUNT
        self._data = bytearray()
        self._lock = threading.Lock()
        self._stopping = False
        self._thread = None
        self.error = None
        for i in range(_COUNT):
            self._queue(i)

    def _queue(self, i):
        h = self._hdrs[i]
        h.lpData = ctypes.cast(self._bufs[i], ctypes.c_void_p)
        h.dwBufferLength = self._buf_len
        h.dwBytesRecorded = 0
        h.dwFlags = 0
        size = ctypes.sizeof(WAVEHDR)
        _check(self._mm.waveInPrepareHeader(self._handle, ctypes.byref(h), size), "prepare")
        _check(self._mm.waveInAddBuffer(self._handle, ctypes.byref(h), size), "add")
        self._queued[i] = True

    def start(self):
        _check(self._mm.waveInStart(self._handle), "start")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        i = 0
        size = ctypes.sizeof(WAVEHDR)
        try:
            while self._queued[i]:
                h = self._hdrs[i]
                if not h.dwFlags & WHDR_DONE:
                    time.sleep(0.005)
                    continue
                self._data += self._bufs[i].raw[:h.dwBytesRecorded]
                _check(self._mm.waveInUnprepareHeader(self._handle, ctypes.byref(h), size), "unprepare")
                self._queued[i] = False
                # 止めた後に箱を積まないよう、止める側と同じ鍵の下で積む
                with self._lock:
                    if not self._stopping:
                        self._queue(i)
                i = (i + 1) % _COUNT
        except OSError as e:
            self.error = str(e)

    def stop(self):
        with self._lock:
            self._stopping = True
            self._mm.waveInReset(self._handle)
        if self._thread is not None:
            self._thread.join(5)
        self._mm.waveInClose(self._handle)
        if self.error:
            raise OSError(self.error)
        return bytes(self._data)

    def save(self, path, pcm):
        with open(path, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE")
            f.write(b"fmt " + struct.pack("<IHHIIHH", 16, 1, self.channels, self.rate,
                                          self.rate * self.channels * 2, self.channels * 2, 16))
            f.write(b"data" + struct.pack("<I", len(pcm)) + pcm)
