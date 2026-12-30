# Vulkan RF decoding and time-base correction on Linux

This experimental backend targets the AMD Ryzen AI Max+ 395 with Radeon 8060S
integrated graphics. Decoding defaults to the CPU. The Linux Vulkan build
supports these modes.

| Flags | RF processing | Time-base correction |
| --- | --- | --- |
| `--vulkan` | CPU | Vulkan 16-tap sinc |
| `--vulkan-verify` | CPU | Vulkan with CPU verification |
| `--vulkan-rf` | VkFFT with per-block CPU comparison and correction | Vulkan with CPU verification |
| `--vulkan-rf --vulkan-verify` | Fail on an RF mismatch | Vulkan with CPU verification |
| `--vulkan-rf-fast` | VkFFT with selective chroma recalculation | Vulkan 16-tap sinc |

**Choose `--vulkan-rf` when output hashes matter.** Checked decoding runs the
CPU RF reference too, so it costs extra time. An RF mismatch logs a warning
and the decoder uses the reference block before any shared video processing.
Field verification stops on a differing float bit before writing that field.
Fast mode skips the full RF reference. Before rounding each chroma sample
to float32 it estimates the accumulated FFT error from the input RMS,
transform length and RMS filter gain. If the two ends of this interval
round differently, the CPU recalculates chroma for that block. Float32 RF
input also uses the CPU chroma filter to preserve SciPy's FFT precision.
This estimate is a heuristic. **Fast mode can produce different files.**
Compare complete captures by SHA-256 on your driver before relying on its
results. The CLI reports the number of blocks and CPU recalculations.

## What runs on the GPU

The C++ cache groups consecutive uncached RF blocks and returns results in
capture order. A reusable double-precision VkFFT plan performs forward and
inverse transforms. A compute shader applies the notch and RF gains, builds
the Hilbert spectrum and splits off the color-under band. Each inverse FFT
runs on a separate region of the same mapped buffer. The FM shader evaluates
the phase difference and the alternate differential signal, restarting at
each block boundary.

The recursive envelope and adaptive high-frequency boost filters run on the
CPU to preserve their evaluation order. When boost is enabled, the RF spectrum
stays resident while the CPU calculates the correction. A second submission
transforms the correction, adds it to the retained spectrum and regenerates
the analytic signal for FM demodulation. The CPU handles spike selection,
chroma delay and DC removal, de-emphasis, sync and downstream color decoding.
Composite chroma and carrier tracking (CAFC) keep their existing CPU filters.
RF debug plots require CPU RF processing.

`--vulkan-batch N` groups 1 through 32 blocks, with a default of 8. The
last partial batch is padded internally. Padding never reaches the decoder.
At 32,768 samples per block, a batch of 8 uses 16 MiB for four complex
spectra, 2 MiB for FM output and 1 MiB for gains, plus VkFFT workspace and
host arrays. Try 4, 8 and 16 on the 8060S and compare end-to-end throughput.

## Check the system

Use a Linux kernel and AMD firmware that support Strix Halo. For a native build,
install a recent Mesa RADV driver. Check that the render node is accessible to
your account and that Vulkan lists the AMD device.

```bash
ls -l /dev/dri/renderD*
vulkaninfo --summary
```

The device must expose Vulkan 1.1, a compute queue, shaderFloat64 and
host-visible coherent storage buffers. The default selector prefers AMD
integrated graphics and skips CPU devices. `--vulkan-device AMD` selects by
case-insensitive substring. Use a more specific substring from the list if
you have multiple AMD devices. Explicit GPU requests fail on initialization
errors. Only checked RF mode substitutes a reference block on a mismatch.

## Build and run with Docker

Run from the root of the checkout. The optional images pin Mesa RADV 25.0.7
from the same Debian snapshot as the CPU build. The build downloads VkFFT
1.3.4 at commit `066a17c17068c0f11c9298d848c2976c71fad1c1` and verifies the
archive hash in [fetch-vkfft.py](fetch-vkfft.py). Docker uses the host kernel
and firmware. Pass through only the render node belonging to your GPU.

```bash
git submodule update --init --depth 1 tests/data
docker build --platform linux/amd64 --target vulkan-base -t vhs:vulkan-base .
docker build --platform linux/amd64 --target vulkan -t vhs:vulkan .
export VHS_RENDER_NODE=/dev/dri/renderD128
docker run --rm --device "$VHS_RENDER_NODE" --entrypoint vulkaninfo vhs:vulkan --summary

mkdir -p out
docker run --rm --device "$VHS_RENDER_NODE" \
    -v "$PWD/tests/data:/in:ro" -v "$PWD/out:/out" vhs:vulkan \
    --vulkan-device AMD --vulkan-rf --vulkan-batch 8 --no_resample --threads 3 \
    --system NTSC --tf VHS -f 17.9 /in/vhs_ntsc.flac /out/vhs_ntsc
```

Keep at least 10 GiB free on the output volume. The Docker `vulkan` target
already passes `--vulkan`. The `--no_resample` flag prevents RF input rate
conversion and leaves time-base correction enabled.

## Verify output files

The [parity runner](README.md) builds the original decoder and committed
candidate in the locked environment. The following commands test the AMD
device and compare the actual TBC, chroma and JSON files by SHA-256.

```bash
VHS_VULKAN=1 VHS_VULKAN_DEVICE=AMD ./docker/parity.sh --unit
VHS_VULKAN_RF=1 VHS_VULKAN_DEVICE=AMD ./docker/parity.sh vhs_ntsc vhs_pal _wow_smooth500
VHS_VULKAN_RF=fast VHS_VULKAN_DEVICE=AMD ./docker/parity.sh vhs_ntsc hi8_pal
```

Use `VHS_VULKAN_RF=verify` to stop on a differing intermediate RF block.
Omit the case names for the full matrix. For a CPU-only CI host set
`VHS_VULKAN_DEVICE=llvmpipe` with `VHS_VULKAN=1`. This exercises the Vulkan
shader on Mesa's software driver without passing through a render device.
It cannot measure hardware performance.

## Measure the 8060S

```bash
docker run --rm --device "$VHS_RENDER_NODE" --entrypoint python \
    -v "$PWD/tools/bench_vulkan.py:/bench.py:ro" vhs:vulkan \
    /bench.py --device AMD --iterations 100
docker run --rm --device "$VHS_RENDER_NODE" --entrypoint python \
    -v "$PWD/tools/bench_vulkan.py:/bench.py:ro" vhs:vulkan \
    /bench.py --device AMD --rf --batch 8 --iterations 30
```

The benchmark alternates CPU and GPU runs and compares their output bytes.
The RF benchmark measures batches of synthetic PAL blocks through the shared
post-filters, excluding the cache, file I/O and field processing. It reports
both hashes and exits with an error on a difference, even if the final TBC
files might match. The field benchmark includes gain preparation,
buffer copies, command submission, synchronization and readback. Device creation
and two warmups are excluded. Ratios above 1 mean lower elapsed time with
Vulkan. Also time a representative capture with the same worker count, input
and decoder settings, using separate output names. Use `--vulkan-rf-fast` for throughput measurements.

## Native build

With an activated Python virtual environment and the project's usual system
dependencies, on Debian or Ubuntu use the following commands.

```bash
sudo apt install libvulkan-dev mesa-vulkan-drivers vulkan-tools glslang-tools glslang-dev pkg-config
export VKFFT_INCLUDE="$PWD/build/vkfft"
python docker/fetch-vkfft.py "$VKFFT_INCLUDE"
VHS_BUILD_VULKAN=1 python -m pip install .
vhs-decode --vulkan-rf --no_resample --threads 3 \
    --system NTSC --tf VHS -f 17.9 tests/data/vhs_ntsc.flac out/checked
python tools/bench_vulkan.py --device AMD
```

The custom shaders compile to embedded SPIR-V during the build. VkFFT
generates its transform kernels at runtime using the linked glslang libraries.
Leave `VKFFT_INCLUDE` unset for a TBC-only build. For an in-place development build use
`VHS_BUILD_VULKAN=1 python setup.py build_ext --inplace` with the build
dependencies installed. Set `PYTHONPATH=.` for the benchmark in that case.

## Shared memory and precision

The TBC shader uses 64 invocations per workgroup. Each invocation applies the
same sixteen float products and ordered double-precision reduction as the CPU.
The CPU retains median-based outlier rejection, recursive gain smoothing and
phase rounding. The shader uses precise arithmetic to prevent contraction.

The lookup table occupies about 4 MiB. The input, sample plan and output
buffers require four bytes per input sample and twenty bytes per output pixel
in total. They grow to the largest field seen and stay mapped across dispatches.
Host-coherent device-local memory is preferred for uploads, and cached memory
for readback. The 128 GB pool remains available to Linux and the rest of the
decoder. No fixed VRAM carve-out or large preallocation is required.
