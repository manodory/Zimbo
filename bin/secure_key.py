"""Store the OpenAI key in the current user's DPAPI-protected registry."""

import ctypes
import winreg
from ctypes import wintypes


_REGISTRY_PATH = r"Software\Zimbo"
_REGISTRY_VALUE = "OpenAiApiKey"
_CRYPTPROTECT_UI_FORBIDDEN = 1


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _crypt(data: bytes, decrypt: bool) -> bytes:
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    protect = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    protect.argtypes = [
        ctypes.POINTER(_DataBlob), ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    ]
    protect.restype = wintypes.BOOL
    buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = _DataBlob(len(data), buffer)
    result = _DataBlob()
    if not protect(ctypes.byref(source), None, None, None, None,
                   _CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.pbData, result.cbData)
    finally:
        kernel32.LocalFree(result.pbData)


def load_openai_key() -> str | None:
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _REGISTRY_PATH) as key:
            data, kind = winreg.QueryValueEx(key, _REGISTRY_VALUE)
    except FileNotFoundError:
        return None
    if kind != winreg.REG_BINARY or not isinstance(data, bytes):
        raise ValueError("The protected OpenAI key in the registry has an invalid format.")
    try:
        return _crypt(data, decrypt=True).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("The protected OpenAI key could not be decoded.") from exc


def save_openai_key(value: str) -> None:
    if not value:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _REGISTRY_PATH, 0, winreg.KEY_SET_VALUE) as key:
                winreg.DeleteValue(key, _REGISTRY_VALUE)
        except FileNotFoundError:
            pass
        return
    protected = _crypt(value.encode("utf-8"), decrypt=False)
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, _REGISTRY_PATH, 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, _REGISTRY_VALUE, 0, winreg.REG_BINARY, protected)
