"""FM demodulation and spike suppression."""
from vhsdecode._native import replace_spikes, unwrap_hilbert

__all__ = ["replace_spikes", "unwrap_hilbert"]
