"""A minimal libretro frontend: loads an emulator core (snes9x) and a ROM, runs frames headless.

FlyPlay drives Super Mario Kart through this instead of stable-retro, which has no Windows build.
It does what the worker needs and nothing more: hold buttons for some frames, keep the last frame,
read the console's RAM, save and load states. No audio, no window.

A libretro core keeps global state, so one process holds one core: run games in parallel across
processes, as the Doom workers do.

    core = Core("data/smk/snes9x_libretro.dll", "data/smk/smk.sfc")
    core.run(B | LEFT, frames=4)
    image = core.grey()      # float32, height x width, 0..255
    byte = core.ram[0x0100]  # SNES work RAM (128 KiB), zero-copy
"""

from __future__ import annotations

import ctypes as C
import os

import numpy as np

# Joypad buttons as bits of the `buttons` argument; bit i is libretro's RETRO_DEVICE_ID_JOYPAD i.
B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT, A, X, L, R = (1 << i for i in range(12))
BUTTONS = dict(B=B, Y=Y, SELECT=SELECT, START=START, UP=UP, DOWN=DOWN, LEFT=LEFT, RIGHT=RIGHT, A=A, X=X, L=L, R=R)

# libretro constants (libretro.h).
_ENV_GET_CAN_DUPE = 3
_ENV_SET_PERFORMANCE_LEVEL = 8
_ENV_GET_SYSTEM_DIRECTORY = 9
_ENV_SET_PIXEL_FORMAT = 10
_ENV_GET_VARIABLE = 15
_ENV_SET_VARIABLES = 16
_ENV_GET_VARIABLE_UPDATE = 17
_ENV_SET_SUPPORT_NO_GAME = 18
_ENV_GET_SAVE_DIRECTORY = 31
_ENV_SET_CONTROLLER_INFO = 35
_ENV_SET_MEMORY_MAPS = 36
_ENV_SET_GEOMETRY = 37
_ENV_EXPERIMENTAL = 0x10000
_ENV_PRIVATE = 0x20000

_PIXEL_0RGB1555, _PIXEL_XRGB8888, _PIXEL_RGB565 = 0, 1, 2
_DEVICE_JOYPAD = 1
_MEMORY_SAVE_RAM, _MEMORY_SYSTEM_RAM = 0, 2

# BT.709 luminance, as the Doom worker uses.
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


class _GameInfo(C.Structure):
    _fields_ = [("path", C.c_char_p), ("data", C.c_void_p), ("size", C.c_size_t), ("meta", C.c_char_p)]


class _Geometry(C.Structure):
    _fields_ = [
        ("base_width", C.c_uint),
        ("base_height", C.c_uint),
        ("max_width", C.c_uint),
        ("max_height", C.c_uint),
        ("aspect_ratio", C.c_float),
    ]


class _Timing(C.Structure):
    _fields_ = [("fps", C.c_double), ("sample_rate", C.c_double)]


class _AvInfo(C.Structure):
    _fields_ = [("geometry", _Geometry), ("timing", _Timing)]


_EnvCb = C.CFUNCTYPE(C.c_bool, C.c_uint, C.c_void_p)
_VideoCb = C.CFUNCTYPE(None, C.c_void_p, C.c_uint, C.c_uint, C.c_size_t)
_AudioCb = C.CFUNCTYPE(None, C.c_int16, C.c_int16)
_AudioBatchCb = C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.c_size_t)
_PollCb = C.CFUNCTYPE(None)
_InputCb = C.CFUNCTYPE(C.c_int16, C.c_uint, C.c_uint, C.c_uint, C.c_uint)


class Core:
    """One emulator core with one game loaded."""

    def __init__(self, core_path: str, rom_path: str, system_dir: str | None = None) -> None:
        self.lib = C.CDLL(os.path.abspath(core_path))
        self.buttons = 0
        self.pixel_format = _PIXEL_0RGB1555
        self._capture = False
        self._frame: np.ndarray | None = None  # raw pixels of the last captured frame
        system_dir = os.path.abspath(system_dir or os.path.dirname(core_path))
        self._dir = C.c_char_p(system_dir.encode())

        # Keep every callback referenced: ctypes frees them otherwise and the core crashes.
        self._cbs = [
            (self.lib.retro_set_environment, _EnvCb(self._environment)),
            (self.lib.retro_set_video_refresh, _VideoCb(self._video)),
            (self.lib.retro_set_audio_sample, _AudioCb(lambda left, right: None)),
            (self.lib.retro_set_audio_sample_batch, _AudioBatchCb(lambda data, frames: frames)),
            (self.lib.retro_set_input_poll, _PollCb(lambda: None)),
            (self.lib.retro_set_input_state, _InputCb(self._input)),
        ]
        for setter, cb in self._cbs:
            setter(cb)

        self.lib.retro_init()
        with open(rom_path, "rb") as f:
            self._rom = f.read()
        self._rom_buf = C.create_string_buffer(self._rom, len(self._rom))
        info = _GameInfo(os.path.abspath(rom_path).encode(), C.cast(self._rom_buf, C.c_void_p), len(self._rom), None)
        self.lib.retro_load_game.restype = C.c_bool
        if not self.lib.retro_load_game(C.byref(info)):
            raise RuntimeError(f"the core would not load {rom_path}")

        av = _AvInfo()
        self.lib.retro_get_system_av_info(C.byref(av))
        self.fps = av.timing.fps

        self.lib.retro_get_memory_data.restype = C.c_void_p
        self.lib.retro_get_memory_size.restype = C.c_size_t
        self.ram = self._memory(_MEMORY_SYSTEM_RAM)
        self.lib.retro_serialize_size.restype = C.c_size_t
        self.lib.retro_serialize.restype = C.c_bool
        self.lib.retro_unserialize.restype = C.c_bool
        self.lib.retro_serialize.argtypes = [C.c_void_p, C.c_size_t]
        self.lib.retro_unserialize.argtypes = [C.c_void_p, C.c_size_t]

    # ---- running ----

    def run(self, buttons: int, frames: int = 1, capture: bool = True) -> None:
        """Hold `buttons` for `frames` frames. Keeps the last frame's image if `capture`."""
        self.buttons = buttons
        for i in range(frames):
            self._capture = capture and i == frames - 1
            self.lib.retro_run()
        self._capture = False

    def rgb(self) -> np.ndarray:
        """The last captured frame as uint8 height x width x 3."""
        f = self._frame
        if f is None:
            raise RuntimeError("no frame captured yet")
        if self.pixel_format == _PIXEL_XRGB8888:
            return f.view(np.uint8).reshape(*f.shape, 4)[..., 2::-1].copy()
        p = f.astype(np.uint32)
        if self.pixel_format == _PIXEL_RGB565:
            r, g, b = (p >> 11) & 31, (p >> 5) & 63, p & 31
            return np.stack([r * 255 // 31, g * 255 // 63, b * 255 // 31], axis=-1).astype(np.uint8)
        r, g, b = (p >> 10) & 31, (p >> 5) & 31, p & 31
        return (np.stack([r, g, b], axis=-1) * 255 // 31).astype(np.uint8)

    def grey(self) -> np.ndarray:
        """The last captured frame in grey, float32 0..255."""
        return self.rgb().astype(np.float32) @ LUMA

    # ---- state ----

    def save_state(self) -> bytes:
        n = self.lib.retro_serialize_size()
        buf = C.create_string_buffer(n)
        if not self.lib.retro_serialize(buf, n):
            raise RuntimeError("the core would not save its state")
        return buf.raw

    def load_state(self, state: bytes) -> None:
        buf = C.create_string_buffer(state, len(state))
        if not self.lib.retro_unserialize(buf, len(state)):
            raise RuntimeError("the core would not load that state")

    def close(self) -> None:
        self.lib.retro_unload_game()
        self.lib.retro_deinit()

    # ---- callbacks from the core ----

    def _memory(self, kind: int) -> np.ndarray:
        ptr = self.lib.retro_get_memory_data(kind)
        size = self.lib.retro_get_memory_size(kind)
        if not ptr or not size:
            return np.zeros(0, dtype=np.uint8)
        return np.ctypeslib.as_array((C.c_uint8 * size).from_address(ptr))

    def _environment(self, cmd: int, data: int | None) -> bool:
        cmd &= ~(_ENV_EXPERIMENTAL | _ENV_PRIVATE)
        if cmd == _ENV_GET_CAN_DUPE:
            C.cast(data, C.POINTER(C.c_bool))[0] = True
            return True
        if cmd == _ENV_SET_PIXEL_FORMAT:
            fmt = C.cast(data, C.POINTER(C.c_int))[0]
            if fmt in (_PIXEL_0RGB1555, _PIXEL_XRGB8888, _PIXEL_RGB565):
                self.pixel_format = fmt
                return True
            return False
        if cmd in (_ENV_GET_SYSTEM_DIRECTORY, _ENV_GET_SAVE_DIRECTORY):
            C.cast(data, C.POINTER(C.c_char_p))[0] = self._dir.value
            return True
        if cmd == _ENV_GET_VARIABLE_UPDATE:
            C.cast(data, C.POINTER(C.c_bool))[0] = False
            return True
        if cmd in (
            _ENV_SET_PERFORMANCE_LEVEL,
            _ENV_SET_VARIABLES,
            _ENV_SET_SUPPORT_NO_GAME,
            _ENV_SET_CONTROLLER_INFO,
            _ENV_SET_MEMORY_MAPS,
            _ENV_SET_GEOMETRY,
        ):
            return True
        return False  # GET_VARIABLE and the rest: the core falls back to its defaults

    def _video(self, data: int | None, width: int, height: int, pitch: int) -> None:
        if not self._capture or not data:
            return  # data is NULL when the core repeats the previous frame
        dtype = np.uint32 if self.pixel_format == _PIXEL_XRGB8888 else np.uint16
        per_row = pitch // np.dtype(dtype).itemsize
        raw = np.ctypeslib.as_array((C.c_uint8 * (pitch * height)).from_address(data))
        self._frame = raw.view(dtype).reshape(height, per_row)[:, :width].copy()

    def _input(self, port: int, device: int, index: int, button: int) -> int:
        if port == 0 and device == _DEVICE_JOYPAD and index == 0 and button < 16:
            return (self.buttons >> button) & 1
        return 0


def squash(image: np.ndarray, side: int) -> np.ndarray:
    """Block-average a grey image down to side x side (the fly's eye image), uint8."""
    h, w = image.shape
    ys = np.linspace(0, h, side + 1).astype(int)
    xs = np.linspace(0, w, side + 1).astype(int)
    rows = np.add.reduceat(image.astype(np.float32), ys[:-1], axis=0)
    blocks = np.add.reduceat(rows, xs[:-1], axis=1) / np.outer(np.diff(ys), np.diff(xs))
    return np.rint(blocks).astype(np.uint8)
