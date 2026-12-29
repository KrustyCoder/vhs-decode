"""FM demodulation and spike suppression."""
from vhsdecode import _native
from vhsdecode._native import replace_spikes, smooth_spikes

__all__ = ["replace_spikes", "smooth_spikes", "unwrap_hilbert"]


def unwrap_hilbert(hilbert, freq_hz):
    return _native.unwrap_hilbert(hilbert, freq_hz)
