"""How a suite ends once its checks are printed."""
import ctypes
import os
import sys


def leave(code=0):
    """End the process now, with `code`. On Windows os._exit still unloads Qt's libraries under its live windows and
    threads, which often crashes (access violation) after every check has passed; TerminateProcess doesn't."""
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "win32":
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.TerminateProcess(k32.GetCurrentProcess(), code)
    os._exit(code)
