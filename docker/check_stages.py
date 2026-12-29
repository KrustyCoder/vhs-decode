"""Run inside the parity container with only the original tree on PYTHONPATH."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numba.typed import List
from scipy.signal import butter

import vhsd_rust as rust
from lddecode.utils import hz_to_output_array, scale_field
from vhsdecode import chroma, demod, doc, linear_filter, sync
from vhsdecode.field import FieldShared


def candidate(name):
    """Load the compiled candidate without replacing reference Python imports."""
    (extension,) = Path("candidate/vhsdecode").glob(f"{name}*.so")
    spec = spec_from_file_location(f"candidate.{name}", extension)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cpp = candidate("_native")
cpp_chroma = candidate("_chroma")
cpp_sync = candidate("sync")
cpp_filter = candidate("linear_filter")


def same(name, expected, actual):
    if (expected.dtype != actual.dtype or expected.shape != actual.shape
            or expected.tobytes() != actual.tobytes()):
        raise AssertionError(f"{name} produced different bytes")


def check_lines():
    # A vertical interval followed by regular pulses with jitter and a missing line.
    for ntsc, lines, count in [(True, (263, 262), 6), (False, (313, 312), 5)]:
        def pulse(kind, position):
            return kind, SimpleNamespace(start=position, len=8), True

        pulses = [pulse(0, 100)]
        offset = 200 if ntsc else 150
        pulses.extend(pulse(1 + i // count, offset + 50 * i) for i in range(3 * count))
        first = offset + 150 * count
        pulses.extend(pulse(0, first + i * 100 + i % 3) for i in range(250) if i != 63)
        for previous in (-1, 0, 1):
            args = pulses, 100., ntsc, lines, count, previous, 0., -1., 0., 75, -1., -1, 0
            expected = sync.get_first_hsync_loc(*args)
            actual = cpp_sync.get_first_hsync_loc(*args)
            if actual[:-1] != expected[:-1]:
                raise AssertionError(f"field sync differs: {actual} vs {expected}")
            same("field boundaries", np.asarray(expected[-1]), np.asarray(actual[-1]))
        args = pulses, first, 10, 100., .2, 255, 1.5
        a, b, last = sync.valid_pulses_to_linelocs(*args)
        x, y, new_last = cpp_sync.valid_pulses_to_linelocs(*args)
        same("line starts", np.asarray(a), x)
        same("line flags", np.asarray(b), y)
        if last != new_last:
            raise AssertionError("last pulse differs")


def check_chroma():
    rng = np.random.default_rng(42)
    width, lines = 910, 263
    n = width * lines
    fsc = 315e6 / 88
    waves = rng.standard_normal((4, n)).astype(np.float32)
    sequence = List()
    for i in range(lines):
        burst = chroma.BurstInfo(i + 1, 0, 60, 30, rng.uniform(-180, 180),
                                 1., 1., rng.normal(), fsc + rng.normal() * 1e3, 0., 0.)
        burst.phase_rotation = i % 4
        burst.phase_correction = 0. if i % 3 else rng.normal()
        sequence.append(burst)
    for dtype in (np.float32, np.float64):
        signal = rng.standard_normal(n).astype(dtype)
        args = 3, lines, width, (70, 130)
        same("burst deemphasis", chroma.burst_deemphasis(signal.copy(), *args),
             cpp_chroma.burst_deemphasis(signal.copy(), *args))
        a, b = np.zeros(n, np.float32), np.zeros(n, np.float32)
        args = 3, width, sequence, waves
        chroma.upconvert_chroma(signal, a, *args)
        cpp_chroma.upconvert_chroma(signal, b, *args)
        same("heterodyne", a, b)
        a, b = signal.copy(), signal.copy()
        args = 1, width, sequence, 629370., fsc, 90., 270.
        chroma.upconvert_chroma_phase_comp(a, *args)
        cpp_chroma.upconvert_chroma_phase_comp(b, *args)
        same("phase compensation", a, b)


def check_stages():
    check_chroma()
    check_lines()
    rng = np.random.default_rng(1347)
    args = *butter(3, .15), 17734475.6
    ref = linear_filter.FiltersClass(*args)
    port = cpp_filter.FiltersClass(*args)
    if ref.rate() != port.rate():
        raise AssertionError("sample rate differs")
    for block in np.array_split(np.linspace(-1., 1., 2048), 3):
        same("streaming filter", ref.lfilt(block), port.lfilt(block))
        same("zero-phase filter", ref.filtfilt(block), port.filtfilt(block))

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
        same("smooth spikes", demod.smooth_spikes(data.copy(), 1e4),
             cpp.smooth_spikes(data.copy(), 1e4))
        for move in (-7, 0, 4):
            x, y = data.copy(), data.copy()
            chroma.shift_chroma_and_remove_dc(x, move)
            cpp.shift_chroma_and_remove_dc(y, move)
            same("DC shift", x, y)
        for func in (chroma.comb_c_ntsc, chroma.comb_c_pal):
            same(func.__name__, func(data.copy(), 455), getattr(cpp, func.__name__)(data.copy(), 455))
        same("chroma", chroma.chroma_to_u16(data), cpp.chroma_to_u16(data))
        # Exercise SIMD remainders and real field lengths. NTSC with
        # --cafc can produce values below -32768 in the last two samples.
        for n in (*range(1, 33), 910 * 263, 1135 * 313):
            values = np.resize(np.array([-40000., 88000., -32767.5], dtype=dtype), n)
            same(f"chroma tail {dtype} {n}", chroma.chroma_to_u16(values),
                 cpp.chroma_to_u16(values))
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
