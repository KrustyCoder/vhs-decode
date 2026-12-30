# Reproducible decode and SHA-256 comparison

For the optional AMD Linux GPU backend, see [Vulkan RF processing and time-base correction](VULKAN.md).

Run these commands from the repository root with Docker BuildKit on Linux x86-64.
Use a checkout containing the baseline commit `15e480ac00941d135f283fbfa1b98dd420097a74`.
The comparison tests **committed HEAD**. Commit local changes before running it.

```bash
git submodule update --init --depth 1 tests/data
docker build --platform linux/amd64 --target base -t vhs:base .
./docker/parity.sh vhs_ntsc vhs_pal
```

The runner checks the RF fixture revision, extracts both commits into a temporary
filesystem and builds both offline in one container. It first compares individual
DSP stages, including array dtypes, shapes and bytes. It then runs each requested
decode with the same input and options and compares SHA-256 manifests. A decode
error, a missing or empty required output, an extra file or a different hash
fails the run. The manifests include luma, chroma where present, unmodified
JSON metadata and Hi-Fi FLAC. The decoder's timing log is excluded.

```bash
# Run pytest on the candidate, including the compression and Hi-Fi tests
./docker/parity.sh --unit

# A video mode, two flag variations and the PAL Hi-Fi fixture
./docker/parity.sh hi8_ntsc _export_raw_tbc _y_comb hifi_pal

# All 26 video captures, 23 flag variations and the Hi-Fi fixture
./docker/parity.sh
```

Standard output contains only matching SHA-256 entries. Diagnostics and diffs
go to standard error. Check the exit code before using the manifest, since an
interrupted or failed run can leave a partial file.

```bash
./docker/parity.sh vhs_ntsc vhs_pal > hashes.tmp && mv hashes.tmp hashes.sha256
```

The [case registry](../tests/integration/cases.sh) also drives the existing video
integration suite. To use a differently tagged base set `VHS_BASE_IMAGE`.
The runner gives the working directory a 12 GiB tmpfs limit because the video
CLI pauses below 10 GiB of free space. Space is allocated on demand and outputs
are discarded after hashing. Allow several GiB of RAM for compilation and decoding.

## Install the candidate in Docker

```bash
docker build --platform linux/amd64 -t vhs:decoder .
docker run --rm --network none vhs:decoder --help
mkdir -p out
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$PWD/tests/data:/in:ro" -v "$PWD/out:/out" vhs:decoder \
    --no_resample --threads 3 --system NTSC --tf VHS -f 17.9 /in/vhs_ntsc.flac /out/vhs_ntsc
```

Keep the worker count fixed when comparing outputs. The parity runner uses
three workers for video and one for Hi-Fi. On the PAL Hi-Fi fixture, changing
from one to two workers changed the final audio samples with both the Python
and C++ schedulers.

Use a volume with at least 10 GiB free for real video output. For Hi-Fi add
`--shm-size=512m --entrypoint hifi-decode` before the image name.

## What is pinned

- The Docker base uses a content digest. Debian packages come from a dated
  Bookworm snapshot. The build verifies the FLAC 1.5.0 source archive by
  SHA-256 for the compression tests. It downloads binary Python dependencies from
  [requirements.lock](requirements.lock) with mandatory hashes. The lock includes
  build tools, the default CLI dependencies and test dependencies. Optional GUI,
  GNU Radio and Intel extras are outside this image.
- Rust and Cython build the original decoder only. The Cargo manifests under
  [reference](reference) are copied from the baseline to fetch its locked crates.
  The candidate builds six C++17 extensions using pybind11. No separate
  native libraries are required for scheduling.
- Both source archives use the same build version `0.0.0` because version
  information is embedded in the JSON. Both runs share the host CPU and kernel.
  Differences in CPU dispatch, OS metadata or build version can affect hashes
  across machines. The check compares both builds on the same host and does
  not modify either decoder's output.
- To refresh the Python lock, use the command at the top of the lockfile with
  uv 0.13.9, review the changes and rebuild the base. To change the baseline,
  update the commit in `parity.sh` and the matching Cargo manifests together.

## Decode orchestration

The CLI and GUI use the same video scheduler. Rebuild the extensions with
`python setup.py build_ext --inplace` after updating a source checkout.

- [TapePipeline](../cpp/pipeline.cpp) drives both the main decode and ME-SECAM
  calibration. It latches the chroma oscillator before starting the next field,
  retires lookahead before retrying a field, orders field writes and schedules
  JSON snapshots. The last snapshot is flushed even after an interrupted decode.
- [BlockCache](../cpp/block_cache.hpp) indexes overlapping RF blocks by sample
  position, prefetches into a bounded cache and assembles results in input order.
  The [worker queues](../cpp/workers.hpp) run inline with `--threads 0`.
  Otherwise one field worker can wait on independent demodulation workers.
  A worker exception propagates to the caller.
- The [Hi-Fi scheduler](../cpp/audio_pipeline.cpp) routes blocks by NUMA node,
  reorders decoded stereo pairs before filtering and waits for output completion.

Python still handles application startup, the GUI, file adapters, field creation,
metadata formatting, Hi-Fi process setup and some signal processing through
NumPy, Numba and SciPy. The separate LaserDisc field loop is unchanged.

Run `python -m pytest -q tests/unit/test_pipeline.py tests/unit/test_audio_pipeline.py`
for focused checks of retries, ordering, shutdown and error handling. Use the
Docker comparisons above to verify actual output files.
