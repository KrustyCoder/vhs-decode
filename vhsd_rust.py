"""Compatibility imports for callers of the former PyO3 module."""
from vhsdecode._native import (
    check_debug,
    complex_angle_py,
    diff_forward_in_place,
    sosfiltfilt,
    sosfiltfilt_f32,
    unwrap_angles,
    unwrap_hilbert,
)


def fallback_vsync_loc_means(demod_05, pulses, sample_freq_mhz, min_len, max_len):
    locations, means = [], []
    offset = int(sample_freq_mhz)
    for i, (start, width, *_) in enumerate(pulses):
        if min_len < width < max_len:
            locations.append(i)
            means.append(float(demod_05[start + offset : start + width - offset].mean()))
    return locations, means
