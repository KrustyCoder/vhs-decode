#!/usr/bin/env bash
# Run from the repository root. Compare committed sources in clean directories.
set -euo pipefail
reference=15e480ac00941d135f283fbfa1b98dd420097a74
candidate=$(git rev-parse HEAD)
data=$(git rev-parse "$reference:tests/data")
if [[ $(git rev-parse "$candidate:tests/data") != "$data" ]]; then
    echo "Candidate and reference specify different RF fixture commits" >&2
    exit 1
fi
if [[ $(git -C tests/data rev-parse HEAD) != "$data" ]] || ! git -C tests/data diff --quiet HEAD; then
    echo "Expected clean RF fixtures at $data. Run git submodule update --init tests/data" >&2
    exit 1
fi
echo "Comparing $reference and $candidate with fixtures $data" >&2
{
    git archive --prefix=reference/ "$reference"
    git archive --prefix=candidate/ "$candidate"
} | docker run --rm -i --network none --shm-size=512m --tmpfs /work:size=12g,exec -w /work \
    -v "$PWD/tests/data:/data:ro" "${VHS_BASE_IMAGE:-vhs:base}" \
    bash -ec 'tar --ignore-zeros -xf -; exec bash candidate/docker/compare.sh "$@"' -- "$@"
