# Linux x86-64. The digest includes GCC, libc and the Rust toolchain.
FROM rust:1.90.0-slim-bookworm@sha256:64232e656c058f4468e8d024e990acff04f0fd5a5c0a88a574dc37773d7325c9 AS base
ENV PATH="/opt/venv/bin:${PATH}" PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0
RUN --mount=type=bind,source=docker,target=/deps \
    --mount=type=secret,id=ca,mode=0444,target=/run/secrets/ca \
    set -eu; \
    ca=/etc/ssl/certs/ca-certificates.crt; \
    if [ -f /run/secrets/ca ]; then ca=/run/secrets/ca; fi; \
    export PIP_CERT="$ca" CARGO_HTTP_CAINFO="$ca"; \
    echo 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20260201T000000Z/ bookworm main' >/etc/apt/sources.list; \
    rm /etc/apt/sources.list.d/debian.sources; \
    apt-get -o Acquire::https::CaInfo="$ca" update; \
    apt-get -o Acquire::https::CaInfo="$ca" install -y --no-install-recommends \
        python3-venv python3-dev g++ make libogg-dev ffmpeg libportaudio2; \
    rm -rf /var/lib/apt/lists/*; \
    SSL_CERT_FILE="$ca" sh /deps/build-flac.sh; \
    python3 -m venv /opt/venv; \
    pip install --no-cache-dir --require-hashes --only-binary=:all: -r /deps/requirements.lock; \
    mkdir -p /tmp/ref/src; cp /deps/reference/Cargo.* /tmp/ref/; \
    cd /tmp/ref; touch src/lib.rs; cargo fetch --locked

ENV CARGO_NET_OFFLINE=true PIP_NO_INDEX=1
# Opt-in Linux Vulkan build. Use a newer RADV for Strix Halo than Bookworm
# ships by default, from the same Debian snapshot as the CPU image.
FROM base AS vulkan-base
RUN --mount=type=bind,source=docker,target=/deps \
    --mount=type=secret,id=ca,mode=0444,target=/run/secrets/ca \
    set -eu; \
    ca=/etc/ssl/certs/ca-certificates.crt; \
    if [ -f /run/secrets/ca ]; then ca=/run/secrets/ca; fi; \
    echo 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20260201T000000Z/ bookworm-backports main' > /etc/apt/sources.list.d/backports.list; \
    apt-get -o Acquire::https::CaInfo="$ca" update; \
    apt-get -o Acquire::https::CaInfo="$ca" install -y --no-install-recommends \
        pkg-config libvulkan-dev glslang-dev glslang-tools vulkan-tools vulkan-validationlayers mesa-vulkan-drivers/bookworm-backports; \
    rm -rf /var/lib/apt/lists/*; \
    SSL_CERT_FILE="$ca" python /deps/fetch-vkfft.py /opt/vkfft
ENV VHS_BUILD_VULKAN=1 VKFFT_INCLUDE=/opt/vkfft

FROM vulkan-base AS vulkan
RUN --network=none --mount=type=bind,target=/src,rw \
    pip install --no-cache-dir --no-build-isolation --no-deps /src && pip check
ENTRYPOINT ["vhs-decode", "--vulkan"]

FROM base AS decoder
RUN --network=none --mount=type=bind,target=/src,rw \
    pip install --no-cache-dir --no-build-isolation --no-deps /src && pip check
ENTRYPOINT ["vhs-decode"]
