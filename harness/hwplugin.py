"""FitomHwIF の実チップのプラグイン（fitom_hw.dll）を ctypes で呼ぶ。

呼び出しの定義は FitomHwIF の plugin_sdk/include/fitom/IHWPlugin.h による。
"""
import ctypes
import json
import os
from pathlib import Path

_H = ctypes.c_void_p
_ERRORS = {-1: "HW_ERR_NOT_FOUND", -2: "HW_ERR_OPEN_FAILED", -3: "HW_ERR_IO", -4: "HW_ERR_INVALID_ARG"}

_REQUIRED = {
    "HWPlugin_GetName": ([], ctypes.c_char_p),
    "HWPlugin_Init": ([ctypes.c_char_p], ctypes.c_int),
    "HWPlugin_Open": ([ctypes.c_char_p, ctypes.POINTER(_H)], ctypes.c_int),
    "HWPlugin_Close": ([_H], None),
    "HWPlugin_Write": ([_H, ctypes.c_uint16, ctypes.c_uint8], ctypes.c_int),
    "HWPlugin_GetClock": ([_H], ctypes.c_int),
    "HWPlugin_Reset": ([_H, ctypes.c_uint], ctypes.c_int),
}


class HwPluginError(RuntimeError):
    pass


def _check(result, what):
    if result != 0:
        raise HwPluginError(f"{what}: {_ERRORS.get(result, result)}")


class HwPlugin:
    def __init__(self, dll_path, profile_path):
        path = Path(dll_path).resolve()
        if not path.is_file():
            raise HwPluginError(f"plugin DLL not found: {path}")
        self._dll_dir = os.add_dll_directory(str(path.parent)) if hasattr(os, "add_dll_directory") else None
        self.path = path
        self._dll = ctypes.CDLL(str(path))
        for name, (args, res) in _REQUIRED.items():
            fn = getattr(self._dll, name)
            fn.argtypes = args
            fn.restype = res
        self._shutdown = getattr(self._dll, "HWPlugin_Shutdown", None)
        if self._shutdown is not None:
            self._shutdown.argtypes = []
            self._shutdown.restype = None
        self.name = self._dll.HWPlugin_GetName().decode("utf-8", "replace")
        _check(self._dll.HWPlugin_Init(str(profile_path).encode("utf-8")), "HWPlugin_Init")

    def open(self, params):
        handle = _H()
        _check(self._dll.HWPlugin_Open(json.dumps(params).encode("utf-8"), ctypes.byref(handle)),
               f"HWPlugin_Open({params})")
        if not handle:
            raise HwPluginError("HWPlugin_Open returned a null handle")
        return handle

    def clock(self, handle):
        return self._dll.HWPlugin_GetClock(handle)

    def write(self, handle, addr, data):
        _check(self._dll.HWPlugin_Write(handle, addr, data), "HWPlugin_Write")

    def reset(self, handle, pulse_us=1000):
        _check(self._dll.HWPlugin_Reset(handle, pulse_us), "HWPlugin_Reset")

    def close(self, handle):
        self._dll.HWPlugin_Close(handle)

    def shutdown(self):
        if self._shutdown is not None:
            self._shutdown()
        if self._dll_dir is not None:
            self._dll_dir.close()
            self._dll_dir = None
