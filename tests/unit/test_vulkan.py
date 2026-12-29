"""Run with VHS_VULKAN_DEVICE=llvmpipe for software Vulkan in CI."""

import os
from pathlib import Path

import numpy as np
import pytest

from vhsdecode._native import scale_field

if os.environ.get("VHS_BUILD_VULKAN") == "1":
    from vhsdecode import _vulkan as vk
else:
    vk = pytest.importorskip("vhsdecode._vulkan")


@pytest.fixture(scope="module")
def gpu():
    return vk.Resampler(os.environ.get("VHS_VULKAN_DEVICE", ""), verify=True)


@pytest.fixture(scope="module")
def lut():
    path = Path(__file__).resolve().parents[2] / "lddecode" / "sinc_lut.npz"
    with np.load(path) as arrays:
        table = arrays["downscale_sinc_lut"]
    table.setflags(write=False)
    return table


def test_reject_unknown_device():
    with pytest.raises(RuntimeError, match="matching"):
        vk.Resampler("vhs-decode-nonexistent-device")


@pytest.mark.parametrize("count", [1, 63, 64, 65, 910 * 263, 1135 * 313])
@pytest.mark.parametrize("smoothing, shift", [(0, 0), (500, 0.167589)])
def test_resample_exact(gpu, lut, count, smoothing, shift):
    rng = np.random.default_rng(42)
    # Strided float64 input exercises the conversion performed on RF records.
    data = rng.normal(4e6, 2e6, size=6 * count + 256)[::2]
    width = 910
    positions = np.linspace(0, len(data) - 10, count + width)
    positions[width] = 0.999999 - shift  # phase 65536, wrapped left edge
    wow = rng.uniform(0.98, 1.02, len(positions))
    wow[::13] = 1.25
    cpu = np.empty(count, dtype=np.float32)
    result = np.empty_like(cpu)
    args = positions, wow, lut, 0, width, smoothing, 15, shift
    scale_field(data, cpu, *args)
    gpu.scale_field(data, result, *args)
    assert result.tobytes() == cpu.tobytes()


def test_mutable_table_reuploaded(gpu, lut):
    table = lut.copy()
    result = np.empty(1, dtype=np.float32)
    for weight in [1.0, 2.0]:
        table[0] = weight
        gpu.scale_field(np.ones(32), result, np.array([10.]), np.ones(1), table, -1, 1)
        assert result[0] == weight * 16


def test_invalid_coordinate_before_gpu_access(gpu, lut):
    result = np.empty(1, dtype=np.float32)
    for coordinate in (-1.0, 24.0, np.nan):
        with pytest.raises(IndexError):
            gpu.scale_field(np.ones(32), result, np.array([coordinate]), np.ones(1), lut, -1, 1)


def test_field_lookahead_and_output_share_resampler(gpu, lut):
    from concurrent.futures import ThreadPoolExecutor

    def resample(index):
        count = 100_001
        data = np.full(count + 16, index + 1, dtype=np.float32)
        result = np.empty(count, dtype=np.float32)
        args = np.arange(count, dtype=np.float64) + 7.5, np.ones(count), lut, -1, 1
        gpu.scale_field(data, result, *args)
        expected = np.empty_like(result)
        scale_field(data, expected, *args)
        assert result.tobytes() == expected.tobytes()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(resample, range(6)))
