"""Mirror Forza Horizon 6 keyboard controls to vJoy device 1."""

import ctypes as ct
from ctypes import wintypes as wt
from pathlib import Path
import os
import time

BINDINGS = (
    (0x20, "Space", "E-brake"),
    (0x50, "P", "Pause"),
    (0x52, "R", "Rewind / Ping"),
    (0x0D, "Enter", "Activate"),
    (0x51, "Q", "Previous Category"),
    (0x45, "E", "Next Category"),
)

user32 = ct.WinDLL("user32")
user32.GetAsyncKeyState.argtypes = [ct.c_int]
user32.GetAsyncKeyState.restype = ct.c_short
user32.GetForegroundWindow.restype = wt.HWND
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ct.POINTER(wt.DWORD)]
kernel32 = ct.WinDLL("kernel32")
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [
    wt.HANDLE, wt.DWORD, wt.LPWSTR, ct.POINTER(wt.DWORD)
]
kernel32.CloseHandle.argtypes = [wt.HANDLE]


def foreground_executable(window):
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(window, ct.byref(pid))
    process = kernel32.OpenProcess(0x1000, False, pid.value)
    if not process:
        return ""
    try:
        path = ct.create_unicode_buffer(32768)
        size = wt.DWORD(len(path))
        if kernel32.QueryFullProcessImageNameW(process, 0, path, ct.byref(size)):
            return Path(path.value).name.lower()
        return ""
    finally:
        kernel32.CloseHandle(process)


def main():
    dll = Path(os.environ["ProgramFiles"]) / "vJoy" / "x64" / "vJoyInterface.dll"
    if not dll.is_file():
        raise SystemExit(f"Install 64-bit vJoy first. DLL missing at {dll}")
    vjoy = ct.CDLL(str(dll))
    vjoy.AcquireVJD.argtypes = [wt.UINT]
    vjoy.GetVJDButtonNumber.argtypes = [wt.UINT]
    vjoy.SetBtn.argtypes = [wt.BOOL, wt.UINT, ct.c_ubyte]
    vjoy.RelinquishVJD.argtypes = [wt.UINT]
    vjoy.RelinquishVJD.restype = None
    device = 1
    if vjoy.GetVJDButtonNumber(device) < len(BINDINGS):
        raise SystemExit("Enable vJoy device 1 with at least 6 buttons in Configure vJoy.")
    if not vjoy.AcquireVJD(device):
        raise SystemExit("Could not acquire vJoy device 1. Close other vJoy feeders.")

    buttons = range(1, len(BINDINGS) + 1)
    sent = [None] * len(buttons)
    last_window = None
    game_focused = False
    print("Forza Horizon 6 wheel buttons. Ctrl+C to stop.")
    for button, (_, key_name, action) in enumerate(BINDINGS, start=1):
        print(f"{key_name} -> joystick button {button} -> {action}")
    try:
        while True:
            window = user32.GetForegroundWindow()
            if window != last_window:
                game_focused = foreground_executable(window) == "forzahorizon6.exe"
                last_window = window
            for button, (key, _, _) in enumerate(BINDINGS, start=1):
                pressed = game_focused and bool(user32.GetAsyncKeyState(key) & 0x8000)
                if pressed != sent[button - 1]:
                    if not vjoy.SetBtn(pressed, device, button):
                        raise SystemExit(f"Could not update vJoy button {button}.")
                    sent[button - 1] = pressed
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        for button in buttons:
            vjoy.SetBtn(False, device, button)
        vjoy.RelinquishVJD(device)


if __name__ == "__main__":
    main()
