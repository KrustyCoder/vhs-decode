#!/usr/bin/env python3
"""Compare warmed CPU and Vulkan resampling or batched RF decoding, including transfers."""

import argparse
import hashlib
from importlib.resources import files
from statistics import median
from time import perf_counter_ns

import numpy as np

from vhsdecode._native import scale_field
from vhsdecode._vulkan import Resampler


def measure(gpu, system, width, lines, iterations):
    count = width * lines
    rng = np.random.default_rng(42)
    # Approximate a 40 MS/s capture and smoothly varying tape speed.
    samples = 667_334 if system == "NTSC" else 800_000
    signal = rng.normal(4e6, 2e6, samples).astype(np.float32)
    positions = np.linspace(8, samples - 10, count + 3 * width)
    wow = 1.0 + 0.02 * np.sin(np.linspace(0, 3 * np.pi, len(positions)))
    with np.load(files("lddecode").joinpath("sinc_lut.npz")) as arrays:
        lut = arrays["downscale_sinc_lut"]
    lut.setflags(write=False)
    args = positions, wow, lut, 2, width, 100, 15, 0.167589
    cpu = np.empty(count, dtype=np.float32)
    result = np.empty_like(cpu)
    cpu_times, gpu_times = [], []
    jobs = [(scale_field, cpu, cpu_times), (gpu.scale_field, result, gpu_times)]
    for i in range(iterations + 2):
        for run, output, timings in jobs:
            start = perf_counter_ns()
            run(signal, output, *args)
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= 2:
                timings.append(elapsed)
        if not np.array_equal(cpu.view(np.uint32), result.view(np.uint32)):
            raise RuntimeError(f"{system} GPU result differs from the CPU")
        jobs.reverse()
    cpu_ms, gpu_ms = median(cpu_times), median(gpu_times)
    print(
        f"{system}  CPU {cpu_ms:.3f} ms  Vulkan {gpu_ms:.3f} ms  "
        f"CPU/Vulkan {cpu_ms / gpu_ms:.2f}x  SHA-256 {hashlib.sha256(result).hexdigest()}"
    )


def measure_rf(device, batch_size, iterations):
    from vhsdecode.process import VHSRFDecode
    from vhsdecode.vulkan_rf import RFBackend

    rf = VHSRFDecode(inputfreq=40, system="PAL")
    backend = RFBackend(rf, device, batch_size, "fast")
    print(f"{backend.gpu.device}  PAL RF  {batch_size} blocks of {rf.blocklen} samples")
    rng = np.random.default_rng(42)
    # Continuous FM test carrier with noise and a varying chroma component.
    t = np.arange(batch_size * rf.blocklen) / rf.freq_hz
    hz = 4.3e6 + 0.5e6 * np.sin(2 * np.pi * 15625 * t)
    signal = 18000 * np.cos(2 * np.pi * np.cumsum(hz) / rf.freq_hz)
    signal += 1800 * np.sin(2 * np.pi * 627000 * t) + rng.normal(0, 100, t.size)
    blocks = list(signal.astype(np.int16).reshape(batch_size, -1))

    def cpu():
        return [rf.demodblock(data=row, cut=True) for row in blocks]

    jobs = [("CPU", cpu), ("Vulkan", lambda: backend.process(blocks))]
    timings = {"CPU": [], "Vulkan": []}
    digests = {}
    for i in range(iterations + 2):
        for name, run in jobs:
            start = perf_counter_ns()
            result = run()
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= 2:
                timings[name].append(elapsed)
            digest = hashlib.sha256()
            for row in result:
                digest.update(row["video"].tobytes())
            if digests.setdefault(name, digest.hexdigest()) != digest.hexdigest():
                raise RuntimeError(f"{name} RF results changed across iterations")
        jobs.reverse()
    for name in timings:
        print(f"{name}  {median(timings[name]):.3f} ms/batch  SHA-256 {digests[name]}")
    if digests["CPU"] != digests["Vulkan"]:
        raise SystemExit("RF block bytes differ. Use --vulkan-rf for checked decoding.")
    print(f"CPU/Vulkan {median(timings['CPU']) / median(timings['Vulkan']):.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="", help="Vulkan device name substring")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--rf", action="store_true", help="Measure the full RF block path")
    parser.add_argument("--batch", type=int, default=8, choices=range(1, 33), metavar="N")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.rf:
        return measure_rf(args.device, args.batch, args.iterations)
    gpu = Resampler(args.device)
    print(f"{gpu.device}  median of {args.iterations} calls after two warmups")
    measure(gpu, "NTSC", 910, 263, args.iterations)
    measure(gpu, "PAL", 1135, 313, args.iterations)


if __name__ == "__main__":
    main()
