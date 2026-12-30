"""Adapter between the native batched RF pipeline and tape-specific filters."""

import logging
import weakref

import numpy as np

from vhsdecode._native import shift_chroma_and_remove_dc
from vhsdecode._vulkan_rf import RF
from vhsdecode.chroma import chroma_block_filter
from vhsdecode.demod import replace_spikes


def _identical(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


class RFBackend:
    def __init__(self, rf, device, batch_size, mode):
        if mode not in {"checked", "verify", "fast"}:
            raise ValueError(f"Unknown RF mode {mode}")
        self.rf = weakref.proxy(rf)
        self.device = device
        self.batch_size = batch_size
        self.mode = mode
        self.corrected = 0
        self.chroma_rechecks = 0
        self.processed = 0
        self.configure()

    def configure(self):
        rf = self.rf
        n = rf.blocklen
        self.chroma = rf.options.color_under and not rf._do_cafc
        gains = np.zeros((n, 4), dtype=np.float64)
        gains[:, 0] = rf.Filters["FVideoNotchF"] if rf._notch is not None else 1
        gains[:, 1] = rf.Filters["RFVideo"]
        gains[:, 2] = rf.Filters["hilbert"]
        if self.chroma:
            k = np.arange(n)
            gains[:, 3] = rf.Filters["FVideoBurstF"][np.minimum(k, n - k)]
        self.gpu = RF(self.device, gains, self.batch_size, rf.freq_hz)

    def _envelope(self, raw, filtered):
        envelopes = []
        high = np.zeros_like(filtered)
        for i, row in enumerate(raw):
            env, boost = self.rf._envelope_boost(row, lambda: filtered[i])
            envelopes.append(env)
            if boost is not None:
                high[i] = boost
        return envelopes, high

    def _cpu_chroma(self, block):
        rf = self.rf
        return chroma_block_filter(
            block, rf.Filters["FVideoBurstF"], rf.blocklen, int(rf.options.chroma_offset)
        )

    def _check(self, block, demod, env, chroma):
        # Compare before applying any stateful equalization or de-emphasis.
        rf = self.rf
        _, cpu, envelope, _ = rf._demod_rf(block)
        color = None
        differences = []
        if not _identical(demod, cpu):
            differences.append("FM")
        if not _identical(env, envelope):
            differences.append("envelope")
        if self.chroma:
            color = self._cpu_chroma(block)
            if not _identical(chroma, color):
                differences.append("chroma")
        if not differences:
            return demod, env, chroma

        message = "Vulkan RF mismatch in " + ", ".join(differences)
        if self.mode == "verify":
            raise RuntimeError(message)
        self.corrected += 1
        if self.corrected == 1:
            logging.getLogger(__name__).warning("%s. Using CPU results for differing blocks.", message)
        return cpu, envelope, color

    def process(self, blocks):
        rf = self.rf
        fm, alternate, color, envelopes, ambiguous = self.gpu.process(
            blocks, self._envelope, rf._high_boost is not None, self.chroma
        )
        results = []
        for i, block in enumerate(blocks):
            demod = fm[i]
            if not rf._disable_diff_demod:
                limit = rf.options.diff_demod_check_value
                if np.max(demod[20:-20]) > limit:
                    demod = replace_spikes(demod, alternate[i], limit)
            chroma = color[i] if self.chroma else None
            if self.chroma:
                # SciPy's real FFT also uses lower precision on float32 input.
                if self.mode == "fast" and (ambiguous[i] or block.dtype == np.float32):
                    chroma = self._cpu_chroma(block)
                    self.chroma_rechecks += 1
                else:
                    shift_chroma_and_remove_dc(chroma, int(rf.options.chroma_offset))
            env = envelopes[i]
            if self.mode != "fast":
                demod, env, chroma = self._check(block, demod, env, chroma)
            results.append(rf._finish_demod(block, demod, env, True, chroma=chroma))
        self.processed += len(results)
        return results
