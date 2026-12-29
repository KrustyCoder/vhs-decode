# Vulkan time-base correction on Linux

This experimental backend targets the AMD Ryzen AI Max+ 395 with Radeon 8060S
integrated graphics. It offloads the 16-tap sinc filter used for luma and chroma
time-base correction. Other stages run on the CPU. The normal build and CLI
use the CPU unless Vulkan is explicitly selected.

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
errors. There is no silent fallback to CPU decoding.

## Build and run with Docker

Run from the root of the checkout. The optional images pin Mesa RADV 25.0.7
from the same Debian snapshot as the CPU build. Docker uses the host kernel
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
    --vulkan-device AMD --vulkan-verify --no_resample --threads 3 \
    --system NTSC --tf VHS -f 17.9 /in/vhs_ntsc.flac /out/vhs_ntsc
```

Keep at least 10 GiB free on the output volume. `--vulkan-verify` computes a
CPU reference for every dispatch and stops at the first differing float bit
before writing that field. Omit it for timing. The Docker `vulkan` target
already passes `--vulkan`. The `--no_resample` flag prevents RF input rate
conversion and leaves time-base correction enabled.

## Verify output files

The [parity runner](README.md) builds the original decoder and committed
candidate in the locked environment. The following commands test the AMD
device and compare the actual TBC, chroma and JSON files by SHA-256.

```bash
VHS_VULKAN=1 VHS_VULKAN_DEVICE=AMD ./docker/parity.sh --unit
VHS_VULKAN=1 VHS_VULKAN_DEVICE=AMD ./docker/parity.sh vhs_ntsc vhs_pal _wow_smooth500
```

Omit the case names for the full matrix. For a CPU-only CI host set
`VHS_VULKAN_DEVICE=llvmpipe` with `VHS_VULKAN=1`. This exercises the Vulkan
shader on Mesa's software driver without passing through a render device.
It cannot measure hardware performance.

## Measure the 8060S

```bash
docker run --rm --device "$VHS_RENDER_NODE" --entrypoint python \
    -v "$PWD/tools/bench_vulkan.py:/bench.py:ro" vhs:vulkan \
    /bench.py --device AMD --iterations 100
```

The benchmark alternates the CPU and GPU runs and checks their output bytes
after each pair. The median time per synthetic field includes gain preparation,
buffer copies, command submission, synchronization and readback. Device creation
and two warmups are excluded. Ratios above 1 mean lower elapsed time with
Vulkan. Also time a representative capture with the same worker count, input
and decoder settings, using separate output names. Do not enable verification
when comparing speeds.

## Native build

With an activated Python virtual environment and the project's usual system
dependencies, on Debian or Ubuntu use the following commands.

```bash
sudo apt install libvulkan-dev mesa-vulkan-drivers vulkan-tools glslang-tools
VHS_BUILD_VULKAN=1 python -m pip install .
vhs-decode --vulkan --vulkan-verify --no_resample --threads 3 \
    --system NTSC --tf VHS -f 17.9 tests/data/vhs_ntsc.flac out/checked
python tools/bench_vulkan.py --device AMD
```

The shader is compiled to embedded SPIR-V during the build. No shader compiler
is required at decode time. For an in-place development build use
`VHS_BUILD_VULKAN=1 python setup.py build_ext --inplace` with the build
dependencies installed. Set `PYTHONPATH=.` for the benchmark in that case.

## Shared memory and precision

The backend uses 64 invocations per workgroup. Each invocation applies the
same sixteen float products and ordered double-precision reduction as the CPU.
The CPU retains median-based outlier rejection, recursive gain smoothing and
phase rounding. The shader uses precise arithmetic to prevent contraction.

The lookup table occupies about 4 MiB. The input, sample plan and output
buffers require four bytes per input sample and twenty bytes per output pixel
in total. They grow to the largest field seen and stay mapped across dispatches.
Host-coherent device-local memory is preferred for uploads, and cached memory
for readback. The 128 GB pool remains available to Linux and the rest of the
decoder. No fixed VRAM carve-out or large preallocation is required.
