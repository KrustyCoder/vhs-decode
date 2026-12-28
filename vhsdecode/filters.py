"""Forward-backward second-order section filters for video and HiFi."""
import numpy as np

from vhsdecode import _native


def sosfiltfilt(sos, data):
    coefficients = np.asarray(sos, dtype=np.float64).ravel()
    order = coefficients.size // 6
    if data.dtype == np.float64:
        return _native.sosfiltfilt(order, coefficients, data)
    if np.iscomplexobj(data):
        raise TypeError("expected a real signal")
    return _native.sosfiltfilt_f32(order, coefficients, np.asarray(data, dtype=np.float32))
