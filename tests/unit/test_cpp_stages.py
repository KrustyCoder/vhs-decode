"""Regression cases for native DSP interfaces and output boundaries."""

import numpy as np
import pytest
from scipy import signal

from vhsdecode import _native
from vhsdecode.linear_filter import FiltersClass


@pytest.mark.parametrize("order", [1, 3, 5, 8])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_iir_block_state(order, dtype):
    b, a = signal.butter(order, 0.13, btype="high")
    filt = FiltersClass(b, a, 17_734_475.6)
    assert filt.rate() == 17_734_475
    data = np.random.default_rng(1024).normal(size=1024).astype(dtype)
    state = signal.lfilter_zi(b, a)
    for block in np.split(data[::2], [113, 233]):
        expected, state = signal.lfilter(b, a, block, zi=state)
        np.testing.assert_array_equal(filt.lfilt(block), expected)
        # Filtering in both directions must leave the streaming state alone.
        np.testing.assert_array_equal(filt.filtfilt(block), signal.filtfilt(b, a, block))


def test_ntsc_chroma_tail():
    # A real AFC decode had negative excursions at the very last sample.
    x = np.full(910 * 263, -40000, dtype=np.float32)
    result = _native.chroma_to_u16(x)
    assert result.dtype == np.uint16
    np.testing.assert_array_equal(result[-3:], [65535, 58303, 58303])


def test_chroma_shift_updates_strided_storage():
    x = np.arange(20, dtype=np.float32)
    expected = x.copy()
    expected[::2] = np.roll(x[::2] - x[::2].mean(), -3)
    _native.shift_chroma_and_remove_dc(x[::2], -3)
    np.testing.assert_array_equal(x, expected)


def test_native_inplace_dtype_and_size_checks():
    with pytest.raises(TypeError):
        _native.shift_chroma_and_remove_dc(np.zeros(16, np.int32), 1)
    with pytest.raises(ValueError):
        _native.replace_spikes(np.zeros(8), np.zeros(7), 2)
    with pytest.raises(ValueError):
        _native.find_dropouts_rf(np.zeros(8), 0, 9, 0.5, 1.1, 1)
    with pytest.raises(ValueError):
        _native.sosfiltfilt(1, np.zeros(5), np.zeros(128))
