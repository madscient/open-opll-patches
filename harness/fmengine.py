"""FmEngineApi の DLL を ctypes で呼ぶ。

呼び出しの定義は FMEngineTest の docs/FmEngineApi.md による。DLL は実行時に読み込むだけで、
エンジンのソースやヘッダーはこのリポジトリに入れない。
"""
import ctypes
import os
from array import array
from pathlib import Path

_ERRORS = {
    -1: "FM_ERR_INVALID_ARG",
    -2: "FM_ERR_UNKNOWN_CHIP",
    -3: "FM_ERR_ALLOC",
    -4: "FM_ERR_UNAVAILABLE",
}

_H = ctypes.c_void_p
_U32 = ctypes.c_uint32
_F = ctypes.c_float
_PF = ctypes.POINTER(ctypes.c_float)

_REQUIRED = {
    "FmEngine_Create": ([_U32], _H),
    "FmEngine_Destroy": ([_H], None),
    "FmEngine_Inquiry": ([_H], _U32),
    "FmEngine_GetSupportedChip": ([_H, _U32], ctypes.c_char_p),
    "FmEngine_AddChip": ([_H, ctypes.c_char_p, _U32, ctypes.POINTER(_U32)], ctypes.c_int),
    "FmEngine_GetChipName": ([_H, _U32], ctypes.c_char_p),
    "FmEngine_GetSampleRate": ([_H], _U32),
    "FmEngine_Write": ([_H, _U32, ctypes.c_uint8, ctypes.c_uint8, _U32], ctypes.c_int),
    "FmEngine_SetGain": ([_H, _U32, _F, _F], ctypes.c_int),
    "FmEngine_GetGain": ([_H, _U32, _PF, _PF], ctypes.c_int),
    "FmEngine_Generate": ([_H, _PF, _PF, _U32], ctypes.c_int),
}
_PARTS = {
    "FmEngine_GetPartCount": ([_H, _U32], _U32),
    "FmEngine_GetPartName": ([_H, _U32, _U32], ctypes.c_char_p),
    "FmEngine_SetPartGain": ([_H, _U32, ctypes.c_char_p, _F, _F], ctypes.c_int),
    "FmEngine_GetPartGain": ([_H, _U32, ctypes.c_char_p, _PF, _PF], ctypes.c_int),
}


class FmEngineError(RuntimeError):
    pass


def _check(result, what):
    if result != 0:
        raise FmEngineError(f"{what}: {_ERRORS.get(result, result)}")


def _bind(dll, table):
    for name, (args, res) in table.items():
        fn = getattr(dll, name)
        fn.argtypes = args
        fn.restype = res


class FmEngine:
    def __init__(self, dll_path, sample_rate):
        path = Path(dll_path).resolve()
        if not path.is_file():
            raise FmEngineError(f"engine DLL not found: {path}")
        self._dll_dir = None
        if hasattr(os, "add_dll_directory"):
            # エンジンの横に置かれた依存 DLL を見つけさせる
            self._dll_dir = os.add_dll_directory(str(path.parent))
        self.path = path
        self._dll = ctypes.CDLL(str(path))
        _bind(self._dll, _REQUIRED)
        self.has_parts = hasattr(self._dll, "FmEngine_GetPartCount")
        if self.has_parts:
            _bind(self._dll, _PARTS)
        self._handle = self._dll.FmEngine_Create(sample_rate)
        if not self._handle:
            raise FmEngineError("FmEngine_Create returned null")
        self.sample_rate = self._dll.FmEngine_GetSampleRate(self._handle)
        self._buf_l = None
        self._buf_r = None

    def close(self):
        if self._handle:
            self._dll.FmEngine_Destroy(self._handle)
            self._handle = None
        if self._dll_dir is not None:
            self._dll_dir.close()
            self._dll_dir = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def supported_chips(self):
        n = self._dll.FmEngine_Inquiry(self._handle)
        return [self._dll.FmEngine_GetSupportedChip(self._handle, i).decode("ascii") for i in range(n)]

    def add_chip(self, name, clock):
        chip_id = _U32()
        _check(self._dll.FmEngine_AddChip(self._handle, name.encode("ascii"), clock, ctypes.byref(chip_id)),
               f"FmEngine_AddChip({name}, {clock})")
        return chip_id.value

    def write(self, chip_id, reg, value, port=0):
        _check(self._dll.FmEngine_Write(self._handle, chip_id, reg, value, port), "FmEngine_Write")

    def set_gain(self, chip_id, left, right):
        _check(self._dll.FmEngine_SetGain(self._handle, chip_id, left, right), "FmEngine_SetGain")

    def parts(self, chip_id):
        if not self.has_parts:
            return []
        n = self._dll.FmEngine_GetPartCount(self._handle, chip_id)
        return [self._dll.FmEngine_GetPartName(self._handle, chip_id, i).decode("ascii") for i in range(n)]

    def set_part_gain(self, chip_id, part, left, right):
        if not self.has_parts:
            raise FmEngineError(f"{self.path.name} has no parts")
        _check(self._dll.FmEngine_SetPartGain(self._handle, chip_id, part.encode("ascii"), left, right),
               f"FmEngine_SetPartGain({part})")

    def generate(self, samples):
        """samples 個の標本を描いて (L, R) を array('f') で返す"""
        if self._buf_l is None or len(self._buf_l) < samples:
            self._buf_l = (ctypes.c_float * samples)()
            self._buf_r = (ctypes.c_float * samples)()
        _check(self._dll.FmEngine_Generate(self._handle, self._buf_l, self._buf_r, samples), "FmEngine_Generate")
        nbytes = samples * 4
        left = array("f")
        right = array("f")
        left.frombytes(bytes(memoryview(self._buf_l).cast("B")[:nbytes]))
        right.frombytes(bytes(memoryview(self._buf_r).cast("B")[:nbytes]))
        return left, right
