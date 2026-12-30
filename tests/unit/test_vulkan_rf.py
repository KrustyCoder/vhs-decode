"""VkFFT operations, block boundaries and bit-exact reference policy."""

import os

import numpy as np
import pytest

from vhsdecode._native import unwrap_hilbert
from vhsdecode.process import VHSRFDecode

if os.environ.get("VHS_BUILD_VULKAN") == "1" and os.environ.get("VKFFT_INCLUDE"):
    from vhsdecode import _vulkan_rf as vk
else:
    vk = pytest.importorskip("vhsdecode._vulkan_rf")

from vhsdecode.vulkan_rf import RFBackend


DEVICE = os.environ.get("VHS_VULKAN_DEVICE", "")


@pytest.fixture(scope="module")
def plan():
    n = 32768
    k = np.arange(n)
    gains = np.ones((n, 4))
    gains[:, 0] = 0.8 + 0.2 * np.cos(k * 2 * np.pi / n)
    gains[:, 1] = 0.8 + 0.1 * np.cos(k * 4 * np.pi / n)
    gains[1:n//2, 2] = 2
    gains[n//2+1:, 2] = 0
    gains[:, 3] = 1 - np.minimum(k, n-k) / n
    return vk.RF(DEVICE, gains, 3, 40e6), gains


@pytest.mark.parametrize("rows,boost,chroma", [(3, False, True), (1, True, False), (2, True, True)])
def test_fft_filter_demod_and_reuse(plan, rows, boost, chroma):
    gpu, gains = plan
    n = len(gains)
    signal = np.random.default_rng(rows).normal(size=(rows, n * 2))[:, ::2]
    spectrum = np.fft.fft(signal)
    filtered = spectrum * gains[:, 0] * gains[:, 1]
    raw = np.fft.ifft(filtered * gains[:, 2]).real.astype("f")
    high = signal * 0.05

    def envelope(actual, before_boost):
        np.testing.assert_array_equal(actual, raw)
        if boost:
            np.testing.assert_allclose(before_boost, np.fft.ifft(filtered).real, atol=1e-12)
        else:
            assert before_boost.shape == (rows, 0)
        return actual, high

    fm, alternate, color, env, ambiguous = gpu.process(list(signal), envelope, boost, chroma)
    assert ambiguous.shape == (rows,)
    np.testing.assert_array_equal(env, raw)
    if boost:
        filtered += np.fft.fft(high)
    analytic = np.fft.ifft(filtered * gains[:, 2])
    for i, block in enumerate(analytic):
        assert fm[i, 0] == alternate[i, 0] == 0
        for output, wave in [(fm, block), (alternate, np.ediff1d(block, to_begin=0))]:
            reference = unwrap_hilbert(wave, 40e6)
            # Some hardware uses an approximate reciprocal in float division.
            if "llvmpipe" in gpu.device:
                np.testing.assert_array_equal(output[i], reference)
            else:
                np.testing.assert_allclose(output[i], reference, atol=12, rtol=0)
    if chroma:
        expected = np.fft.ifft(spectrum * gains[:, 3]).real.astype("f")
        np.testing.assert_array_equal(color, expected)
    else:
        assert color.shape == (rows, 0)


def test_invalid_batch(plan):
    gpu, gains = plan
    block = np.zeros(len(gains))
    for blocks in [[], [block] * 4, [block[:-1]]]:
        with pytest.raises(ValueError):
            gpu.process(blocks, lambda *_: None, False, False)
    with pytest.raises(ValueError, match="boost dimensions"):
        gpu.process([block], lambda *_: ([], block), True, False)


def test_checked_output_and_strict_mismatch(monkeypatch):
    rf = VHSRFDecode(inputfreq=40, system="PAL")
    backend = RFBackend(rf, DEVICE, 2, "checked")
    block = np.random.default_rng(42).integers(-32000, 32000, size=rf.blocklen, dtype=np.int16)
    expected = rf.demodblock(data=block, cut=True)["video"]
    actual = backend.process([block])[0]["video"]
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()

    # Signed zero compares equal numerically but changes the output bytes.
    cpu = np.array([0.0])
    env = np.ones(1)
    monkeypatch.setattr(rf, "_demod_rf", lambda _: (block, cpu, env, None))
    backend.chroma = False
    corrected = backend.corrected
    assert backend._check(block, -cpu, env, None)[0] is cpu
    assert backend.corrected == corrected + 1
    backend.mode = "verify"
    with pytest.raises(RuntimeError, match="mismatch in FM"):
        backend._check(block, -cpu, env, None)


def test_chroma_rounding_guard(plan):
    gpu, gains = plan
    # The chroma DC gain is exactly 1. The second value is halfway between
    # adjacent float32 values, so a tiny FFT error can change the stored bit.
    one = np.ones(len(gains))
    midpoint = one + 2.0**-24
    *_, ambiguous = gpu.process(
        [one, midpoint], lambda raw, _: (raw, None), False, True
    )
    np.testing.assert_array_equal(ambiguous, [False, True])
