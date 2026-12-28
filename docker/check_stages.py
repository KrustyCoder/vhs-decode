"""Run inside the parity container with only the original tree on PYTHONPATH."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from scipy.signal import butter

import vhsd_rust as rust
from lddecode.utils import hz_to_output_array, scale_field
from vhsdecode import chroma, demod, doc
from vhsdecode.field import FieldShared

# Import the candidate extension independently of the reference Python package.
(extension,) = Path("candidate/vhsdecode").glob("_native*.so")
spec = spec_from_file_location("_native", extension)
cpp = module_from_spec(spec)
spec.loader.exec_module(cpp)


def same(name, expected, actual):
    if (expected.dtype != actual.dtype or expected.shape != actual.shape
            or expected.tobytes() != actual.tobytes()):
        raise AssertionError(f"{name} produced different bytes")


def check_stages():
    rng = np.random.default_rng(1347)
    samples = np.load("/data/hilbert_data.npz")["data"]
    for n in (1, 8, 9, 17, len(samples)):
        args = samples[:n], 40e6
        same("Hilbert", rust.unwrap_hilbert(*args), cpp.unwrap_hilbert(*args))

    a = rng.standard_normal(65536) * 4e6
    b = rng.standard_normal(len(a)) * 2e6
    same("spikes", demod.replace_spikes(a.copy(), b, 6e6), cpp.replace_spikes(a.copy(), b, 6e6))

    for dtype in (np.float32, np.float64):
        function = "sosfiltfilt_f32" if dtype == np.float32 else "sosfiltfilt"
        for order in (1, 2, 3, 4, 5, 8, 12):
            sos = butter(order, 0.07, output="sos")
            args = len(sos), sos.ravel(), rng.normal(size=32768).astype(dtype)
            same(function, getattr(rust, function)(*args), getattr(cpp, function)(*args))

        data = rng.standard_normal(32768).astype(dtype) * 12000
        for move in (-7, 0, 4):
            x, y = data.copy(), data.copy()
            chroma.shift_chroma_and_remove_dc(x, move)
            cpp.shift_chroma_and_remove_dc(y, move)
            same("DC shift", x, y)
        for func in (chroma.comb_c_ntsc, chroma.comb_c_pal):
            same(func.__name__, func(data.copy(), 455), getattr(cpp, func.__name__)(data.copy(), 455))
        same("chroma", chroma.chroma_to_u16(data), cpp.chroma_to_u16(data))
        args = data + 4e6, 4135792.3, 7142.85714, 256, -40., 457.33
        same("luma", hz_to_output_array(*args), cpp.hz_to_output_array(*args))
        args = data[::2], 0, len(data) // 2, -2000., 1.4, 8
        if doc.find_dropouts_rf(*args) != cpp.find_dropouts_rf(*args):
            raise AssertionError("dropout intervals differ")

    signal = np.tile(np.r_[np.ones(80), np.zeros(20)], 100)
    args = signal, 20, 10, 100, 4, 0., 1.
    expected, *levels = FieldShared._get_pulses(*args)
    result, *new_levels = cpp.get_pulses(*args)
    same("pulses", expected, result)
    same("levels", np.asarray(levels), np.asarray(new_levels))

    buf = (rng.standard_normal(800000) * 2e6 + 4e6).astype(np.float32)
    positions = np.linspace(15, 799000, 320000)
    wow = rng.uniform(0.98, 1.02, len(positions))
    lut = np.load("reference/lddecode/sinc_lut.npz")["downscale_sinc_lut"]
    for smoothing in (0, 500):
        args = positions, wow, lut, 2, 910, smoothing, 15, 0.167589
        x = np.empty(310000, np.float32)
        y = np.empty_like(x)
        scale_field(buf, x, *args)
        cpp.scale_field(buf, y, *args)
        same("time-base correction", x, y)


if __name__ == "__main__":
    check_stages()
    print("C++ stage outputs match the pinned reference")
